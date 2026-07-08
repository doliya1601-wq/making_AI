import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json());

// Lazy-loaded GoogleGenAI helper
let genAIClient: GoogleGenAI | null = null;

function getGenAI(): GoogleGenAI {
  if (!genAIClient) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      throw new Error("GEMINI_API_KEY environment variable is not configured. Please add it in Settings > Secrets.");
    }
    genAIClient = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return genAIClient;
}

// 1. API Endpoint: Chat Completion
app.post("/api/chat", async (req, res) => {
  try {
    const { message, history = [], profile, persona } = req.body;

    if (!message) {
      return res.status(400).json({ error: "Message is required." });
    }

    const ai = getGenAI();

    // Construct the customized System Instruction based on Persona and User Profile
    let systemInstruction = "You are a helpful AI assistant.";
    if (persona) {
      systemInstruction = `You are a personalized AI Assistant named "${persona.name}".\n\nASSISTANT PERSONA GUIDELINES:\n${persona.systemInstruction}`;
    }

    if (profile) {
      const { name, bio, preferences, facts = [] } = profile;
      let profileBlock = "\n\nUSER PERSONALIZATION PROFILE (CRITICAL CONTEXT):\n";
      profileBlock += `- User's Name: ${name || "User"}\n`;
      if (bio) profileBlock += `- User's Bio/Background: ${bio}\n`;
      if (preferences) profileBlock += `- User's Preferences: ${preferences}\n`;
      if (facts.length > 0) {
        profileBlock += `- Facts we know about the user:\n`;
        facts.forEach((f: string) => {
          profileBlock += `  * ${f}\n`;
        });
      }
      profileBlock += `\nINSTRUCTION FOR PERSONALIZATION:\n`;
      profileBlock += `1. Gently tailor your tone, vocabulary, depth of explanation, and topics of interest to align with this user profile.\n`;
      profileBlock += `2. Address the user by their name ("${name || "User"}") naturally, but do not overdo it.\n`;
      profileBlock += `3. Reference known facts or preferences *only* when they are directly or conceptually relevant to the conversation. Do not force them in.\n`;
      profileBlock += `4. Keep the conversation engaging and highly tailored, acting as the chosen persona while respecting their preferences.`;

      systemInstruction += profileBlock;
    }

    // Map history to the format Gemini expects: contents should be Content[]
    // Each content has parts, role can be "user" or "model"
    const contents: any[] = [];

    // Add conversation history
    history.forEach((msg: any) => {
      contents.push({
        role: msg.role === "user" ? "user" : "model",
        parts: [{ text: msg.text }],
      });
    });

    // Add current user message
    contents.push({
      role: "user",
      parts: [{ text: message }],
    });

    // Use gemini-3.5-flash for speed and versatility
    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents,
      config: {
        systemInstruction,
        temperature: persona?.temperature !== undefined ? parseFloat(persona.temperature) : 0.7,
      },
    });

    const replyText = response.text || "I apologize, but I could not formulate a response.";

    res.json({ text: replyText });
  } catch (error: any) {
    console.error("Error in /api/chat:", error);
    res.status(500).json({ error: error.message || "An error occurred while generating a response." });
  }
});

// 2. API Endpoint: Extract Profile Insights/Facts from Conversation
app.post("/api/analyze-profile", async (req, res) => {
  try {
    const { history = [], currentFacts = [] } = req.body;

    if (history.length === 0) {
      return res.json({ newFacts: [] });
    }

    const ai = getGenAI();

    // Compile conversation text for analysis
    let convoText = "Conversation history:\n";
    history.slice(-10).forEach((msg: any) => {
      convoText += `${msg.role === "user" ? "User" : "AI"}: ${msg.text}\n`;
    });

    const existingFactsBlock = currentFacts.length > 0 
      ? `Currently known facts about this user:\n${currentFacts.map((f: string) => `- ${f}`).join("\n")}`
      : "No facts are currently known about this user.";

    const promptText = `Analyze the following conversation segment between a user and an AI. Your task is to extract new key details, explicit preferences, professional backgrounds, hobbies, goals, or facts about the User that would make future conversations more personalized and tailored.

${existingFactsBlock}

Guidelines:
1. ONLY extract clear, explicit statements of fact or preference. Do not guess, assume, or generalize.
2. Do not extract temporary status updates (e.g., "I am drinking coffee right now"), extract stable personal details instead (e.g., "Loves coffee", "Drinks coffee while working").
3. Avoid duplicate or overlapping facts with the current list of known facts.
4. If there are no new facts or details, simply return an empty list.

Return a JSON array containing ONLY the new extracted facts as plain strings. Example format:
["Loves hiking", "Is a frontend developer", "Wants to learn conversational Spanish"]`;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: promptText + "\n\n" + convoText,
      config: {
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.ARRAY,
          items: {
            type: Type.STRING,
          },
          description: "List of new facts extracted about the user.",
        },
      },
    });

    const jsonText = response.text?.trim() || "[]";
    let newFacts: string[] = [];
    try {
      newFacts = JSON.parse(jsonText);
    } catch {
      newFacts = [];
    }

    // Sanitize facts to ensure they are valid strings
    newFacts = newFacts.filter((f) => typeof f === "string" && f.trim().length > 0);

    res.json({ newFacts });
  } catch (error: any) {
    console.error("Error in /api/analyze-profile:", error);
    res.status(500).json({ error: error.message || "An error occurred during profile analysis." });
  }
});

// Start server helper
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
