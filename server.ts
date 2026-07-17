import express from "express";
import path from "path";
import dotenv from "dotenv";
import { GoogleGenAI, Type } from "@google/genai";
import { createServer as createViteServer } from "vite";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json());

// API health endpoint
app.get("/api/health", (req, res) => {
  res.json({ status: "ok" });
});

// Lazy loader/client for Gemini to prevent startup crash if GEMINI_API_KEY is not defined
let aiClient: GoogleGenAI | null = null;

function getGeminiClient(): GoogleGenAI {
  if (!aiClient) {
    const key = process.env.GEMINI_API_KEY;
    // We instantiate even if key is missing, but we'll guard calls
    aiClient = new GoogleGenAI({
      apiKey: key || "MOCK_KEY",
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return aiClient;
}

// Low-bandwidth local rule-based fallback if Gemini API is unavailable or fails
function getLocalFallbackResponse(message: string, patientName: string, medicationInfo: string) {
  const normalized = message.toLowerCase().trim();
  const positiveKeywords = ["yes", "taken", "took", "done", "did", "yep", "yeah", "just did", "got it", "i took", "confirm"];
  const negativeKeywords = ["no", "skip", "missed", "not yet", "haven't", "forgot", "won't", "cant", "can't"];

  let statusConfirmed = false;
  let statusMissed = false;
  let isMedQuestion = false;
  let reply = "";

  // Check confirmations
  if (positiveKeywords.some(keyword => normalized.includes(keyword))) {
    statusConfirmed = true;
    reply = `HEALTH-BOT: Thank you, ${patientName}! Dose recorded. Keep up the good work!`;
  } else if (negativeKeywords.some(keyword => normalized.includes(keyword))) {
    statusMissed = true;
    reply = `HEALTH-BOT: Got it, ${patientName}. Please try to take your medication as soon as possible. Feel free to ask if you have any side effects.`;
  } else {
    isMedQuestion = true;
    if (normalized.includes("water") || normalized.includes("milk") || normalized.includes("food") || normalized.includes("stomach")) {
      reply = `HEALTH-BOT: For ${medicationInfo}, it is generally best taken with water. Check the packaging or reply with specific questions. Consult your doctor if unsure.`;
    } else if (normalized.includes("dizzy") || normalized.includes("hurt") || normalized.includes("sick") || normalized.includes("pain")) {
      reply = `HEALTH-BOT: I'm sorry you feel unwell. If you experience severe side effects, please contact your rural health center or family immediately.`;
    } else {
      reply = `HEALTH-BOT: Hello ${patientName}. I'm here to support your health. Did you take your scheduled medications (${medicationInfo})? Reply YES or NO.`;
    }
  }

  return { reply, statusConfirmed, statusMissed, isMedQuestion };
}

// Express Chatbot API Route
app.post("/api/chat", async (req, res) => {
  const { message, history, patientName, medicationInfo, lastReminder } = req.body;

  if (!message) {
    res.status(400).json({ error: "Message is required." });
    return;
  }

  const patient = patientName || "Patient";
  const meds = medicationInfo || "prescribed medications";
  const lastRem = lastReminder || "Medication Reminder";

  // Check if API key is provided and looks valid
  const key = process.env.GEMINI_API_KEY;
  if (!key || key === "MY_GEMINI_API_KEY" || key.trim() === "") {
    console.log("No valid GEMINI_API_KEY environment variable. Using rule-based fallback response.");
    const fallback = getLocalFallbackResponse(message, patient, meds);
    res.json(fallback);
    return;
  }

  try {
    const ai = getGeminiClient();
    
    // Construct conversation history context for Gemini
    const formattedHistory = (history || []).map((h: { sender: string; text: string }) => {
      return `${h.sender === "patient" ? "Patient" : "HealthBot"}: ${h.text}`;
    }).join("\n");

    const systemInstruction = `You are a low-bandwidth, text-only SMS and WhatsApp healthcare bot named "HealthBot" designed for elderly, disabled, or rural patients in remote areas.
Your primary job is to help patients stay on track with their medications, answer queries, and maintain adherence.
You must communicate in an extremely warm, empathetic, simple, and concise manner. Avoid long paragraphs and medical jargon.
Your replies should fit within a standard 160-character SMS limit where possible, using simple steps. No emojis unless extremely basic (like a smiley or checkmark).

The patient you are chatting with is: ${patient}.
Their prescribed medications/dosages: ${meds}.
The last reminder sent to them: "${lastRem}".

Contextual conversation history:
${formattedHistory}

Analyze the patient's incoming message: "${message}":
1. Determine if they are confirming that they have TAKEN or completed their scheduled medication (e.g., "taken", "yes", "done", "did it", "just took it", "took metformin"). If so, set statusConfirmed to true.
2. Determine if they are saying they did NOT take it, are SKIPPING it, or forgot it (e.g., "no", "skip", "missed", "not yet", "haven't", "forgot", "won't take it"). If so, set statusMissed to true.
3. If they are asking a general health/medication question or complaining about side effects, provide a simple, direct, safe, comforting answer. Remind them to contact their doctor or health clinic if symptoms persist.
4. Output your response STRICTLY as a JSON object matching this schema:
{
  "reply": "Concise text response (max 160-200 characters) suited for an elderly/rural patient. Simple, large-capitalization if helpful, highly readable.",
  "statusConfirmed": true/false,
  "statusMissed": true/false,
  "isMedQuestion": true/false
}`;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: message,
      config: {
        systemInstruction,
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            reply: {
              type: Type.STRING,
              description: "The concise text reply to send to the patient via simulated SMS. Max 160-200 characters. Clean, compassionate, simple.",
            },
            statusConfirmed: {
              type: Type.BOOLEAN,
              description: "Set to true ONLY if the patient confirms they have taken the medication.",
            },
            statusMissed: {
              type: Type.BOOLEAN,
              description: "Set to true if the patient says they missed, skipped, or forgot to take the medication.",
            },
            isMedQuestion: {
              type: Type.BOOLEAN,
              description: "Set to true if they ask a question about medication timings, side effects, dietary constraints, or general health.",
            },
          },
          required: ["reply", "statusConfirmed", "statusMissed", "isMedQuestion"],
        },
      },
    });

    const textOutput = response.text;
    if (textOutput) {
      try {
        const parsed = JSON.parse(textOutput.trim());
        res.json(parsed);
      } catch (err) {
        console.error("Error parsing Gemini JSON output, using local fallback parser.", err);
        const fallback = getLocalFallbackResponse(message, patient, meds);
        res.json(fallback);
      }
    } else {
      throw new Error("Empty response from Gemini API");
    }
  } catch (error) {
    console.error("Gemini API call failed, using rule-based fallback response.", error);
    const fallback = getLocalFallbackResponse(message, patient, meds);
    res.json(fallback);
  }
});

// Vite & Static file hosting setup
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
    console.log("Vite development middleware mounted.");
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
    console.log("Static production assets mounted from /dist.");
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on port ${PORT}`);
  });
}

startServer();
