import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

// Increase payload limits for datasets
app.use(express.json({ limit: "50mb" }));
app.use(express.urlencoded({ limit: "50mb", extended: true }));

let ai: GoogleGenAI | null = null;

function getGeminiClient(): GoogleGenAI {
  if (!ai) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      console.warn("GEMINI_API_KEY is not defined. Features requiring AI will be unavailable or fail gracefully.");
    }
    ai = new GoogleGenAI({
      apiKey: apiKey || "MOCK_KEY",
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return ai;
}

// REST API for Data Analysis
app.post("/api/analyze", async (req, res: express.Response): Promise<void> => {
  try {
    const { datasetSummary, columns, sampleRows, stats, cleaningSteps, customFocus } = req.body;

    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      res.status(400).json({
        error: "Missing GEMINI_API_KEY. Please set the API key in the Segments panel to unlock AI features.",
      });
      return;
    }

    const client = getGeminiClient();

    const prompt = `
You are an Elite Data Science Consultant and Lead Data Analyst. 
The user has provided a dataset to you. Your mission is to perform a comprehensive, professional, and deep Exploratory Data Analysis (EDA), identify trends, outline predictive/prescriptive outcomes, and document clear actions.

DATASET METADATA & PROFILE:
- Dimensions: ${datasetSummary.rowCount} rows × ${datasetSummary.colCount} columns
- Detected Columns & Core Types: ${JSON.stringify(columns)}
- Descriptive Stats per Column: ${JSON.stringify(stats)}
- Sample Rows (first few): ${JSON.stringify(sampleRows)}
- Cleaning History / Steps performed so far: ${JSON.stringify(cleaningSteps)}
${customFocus ? `- Specific User Request/Analytical Focus: ${customFocus}` : ""}

Please output a highly detailed, professional analysis divided into the following structured sections:

1. 📂 **Executive Summary & Data Quality Assessment**
   - Provide an expert high-level overview of this dataset's context, strengths, and flaws.
   - Critique the quality, completeness, and state of the data based on null frequencies and cardinality.

2. 🔍 **Key Statistical & Relational Discoveries**
   - Highlight the most significant statistical facts (mean outliers, skewed distributions, cardinalities, correlations).
   - Point out interesting relationships or patterns across specific columns.

3. 🔮 **Predictive Scenarios & Possible Outcomes**
   - Detail 3 distinct potential outcomes, projections, or future scenarios implied by the current metrics (e.g., if sales continue this trajectory, if customer support loads increase, what the risk factors are).
   - Estimate target trends and opportunities based on the statistical properties.

4. 🛠️ **Strategic Prescriptive Actions (Directives)**
   - Offer concrete, actionable business recommendations or corrective strategies based on the insights.
   - Make these highly specific to the content of this dataset.

5. 💡 **Recommended Next-Stage Data Tasks**
   - Suggest further complex queries, advanced visualizations (e.g., multi-variable distribution, heatmaps), or simple predictive modeling (e.g., regression, clustering, classification) that can be run on this set.

Adopt an engaging, objective, and deeply analytical tone. Use rich Markdown elements (bolding, custom callouts, tabular summaries where helpful, blockquotes) to make your report look exceptionally polished and visually stunning. Do not mention artificial or synthetic placeholder text. Use the real column names and real numerical statistics in your commentary.
`;

    const response = await client.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
    });

    res.json({
      analysis: response.text,
    });
  } catch (error: any) {
    console.error("Analysis API Error:", error);
    res.status(500).json({ error: error.message || "Internal server error during analysis." });
  }
});

app.post("/api/ask-analyst", async (req, res: express.Response): Promise<void> => {
  try {
    const { question, datasetSummary, columns, sampleRows, stats, cleaningSteps } = req.body;

    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      res.status(400).json({
        error: "Missing GEMINI_API_KEY. Please configure your API key in Secrets panel.",
      });
      return;
    }

    const client = getGeminiClient();

    const prompt = `
You are an Expert Data Analyst. You are working with a dataset that has:
- Rows: ${datasetSummary.rowCount}, Columns: ${datasetSummary.colCount}
- Columns & Types: ${JSON.stringify(columns)}
- Descriptive Stats: ${JSON.stringify(stats)}
- Cleaning Log: ${JSON.stringify(cleaningSteps)}
- Sample Rows: ${JSON.stringify(sampleRows)}

The user asks this specific question about the dataset: "${question}"

Provide an expert, professional, and clear answer. Ground your answers strictly on the dataset's numerical properties, statistical details, and domain logic. If you suggest calculations, write down the formula or step-by-step logic.
Format your output with clean Markdown. Keep it strictly professional, readable, and action-oriented.
`;

    const response = await client.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
    });

    res.json({
      answer: response.text,
    });
  } catch (error: any) {
    console.error("Ask-Analyst API Error:", error);
    res.status(500).json({ error: error.message || "Internal server error during conversation." });
  }
});

// Suggest potential visualizations based on dataset metadata
app.post("/api/suggest-charts", async (req, res: express.Response): Promise<void> => {
  try {
    const { columns, stats, sampleRows } = req.body;

    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      res.status(400).json({
        error: "Missing GEMINI_API_KEY. Please set the API key in the Secrets panel to unlock AI features.",
      });
      return;
    }

    const client = getGeminiClient();

    const prompt = `
You are a Senior Data Visualization Expert and Executive Dashboard Architect.
Analyze the following dataset metadata to suggest 5 to 7 highly creative, logical, and business-critical chart visualizations that would help stakeholders gain deep insights.

DATASET SCHEMA & SHAPE:
- Columns: ${JSON.stringify(columns)}
- Column Statistics: ${JSON.stringify(stats)}
- Representative Samples: ${JSON.stringify(sampleRows)}

For each chart recommendation, formulate it as a structured JSON object.
Output MUST be a single, strict, valid JSON array containing exactly these properties:
[
  {
    "title": "descriptive bold headline for this visual",
    "chartType": "bar" | "stackedBar" | "line" | "area" | "pie" | "scatter" | "composed",
    "xAxisCol": "exact_column_name_for_x_axis",
    "yAxisCol": "exact_numeric_column_name_for_y_axis" (or empty string "" if aggregation is "count"),
    "aggregationMode": "count" | "sum" | "avg" | "raw",
    "theme": "ocean" | "emerald" | "slate" | "sunset" | "electric",
    "reason": "short explanation of what business question or trend this chart clarifies"
  }
]

Ensure xAxisCol exists in the column list. Ensure yAxisCol exists in the columns list and is numeric (unless aggregation is "count").
Output ONLY raw, stringified JSON array. Do not wrap code in markdown accents like \`\`\`json. Output must be directly parsable.
`;

    const response = await client.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
    });

    let cleanedText = response.text || "[]";
    cleanedText = cleanedText.replace(/```json/g, "").replace(/```/g, "").trim();

    try {
      const suggested = JSON.parse(cleanedText);
      res.json({ suggested });
    } catch (parseErr) {
      console.error("JSON parsing of Gemini suggest response failed. Text was:", cleanedText);
      res.status(500).json({ error: "Gemini did not return valid JSON. Please try again." });
    }
  } catch (error: any) {
    console.error("Suggest-Charts API Error:", error);
    res.status(500).json({ error: error.message || "Internal server error during recommendation." });
  }
});

// Suggest advanced, intelligent statistical data cleaning suggestions using Gemini
app.post("/api/suggest-cleaning", async (req, res: express.Response): Promise<void> => {
  try {
    const { columns, stats, sampleRows } = req.body;

    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      res.status(400).json({
        error: "Missing GEMINI_API_KEY. Please set the API key in the Secrets panel to unlock AI features.",
      });
      return;
    }

    const client = getGeminiClient();

    const prompt = `
You are a Senior Data Cleansing Specialist, Data Quality Engineer, and Lead Data Scientist.
Analyze the following dataset's schema variables, metrics, null distributions, and head sample data rows to identify 4 to 6 highly specific, actionable, and state-of-the-art cleaning or structural alignment recommendations.

DATASET SCHEMA, METRIC CARDINALITIES & PROFILE:
- Columns & Types: ${JSON.stringify(columns)}
- Column Statistics Summary: ${JSON.stringify(stats)}
- Sample Rows (first 10 rows): ${JSON.stringify(sampleRows)}

Your recommendations MUST be returned as a strict JSON array of objects.
Choose from these runnable recipe types to generate highly tailored cleansers:
1. "strip_symbols" -> strips cluttering marks like "$", "€", "£", ",", "%", etc., and optionally parses to numeric float.
2. "find_replace" -> standardizes spelling variants or messy categoricals (e.g., mapping ["US", "USA", "us"] -> "United States"). Do not recommend trivial casing if standard casing handles it.
3. "filter_bounds" -> filters out of range outlier rows (e.g. negative ages, values > threshold).
4. "split_column" -> splits a dirty combined attribute on a character (like splitter " ", ",", "-", "/") into new separate dimensions.
5. "extract_datetime" -> extracts a year, month, or day of week from a date string into a new column.
6. "smart_bucket" -> groups sparsely distributed category items (frequency < threshold) into a unified "Other" basket.
7. "fill_custom" -> fills empty/null strings or values with a sensible intelligent default.

Each object in the array MUST strictly have these attributes:
{
  "id": "sug_clean_unique_slug",
  "title": "Short descriptive bold title (e.g. 'Clean Currency & Parse Revenue')",
  "desc": "Deep, context-specific reason based on real sample data values why this is recommended and what it will remediate.",
  "impact": "high" | "medium" | "low",
  "columnName": "exact_column_name_affected",
  "recipeType": "strip_symbols" | "find_replace" | "filter_bounds" | "split_column" | "extract_datetime" | "smart_bucket" | "fill_custom",
  "params": {
    // If recipeType is "strip_symbols":
    //   "charsToStrip": ["$", ",", "%"], "castToNumeric": true
    // If recipeType is "find_replace":
    //   "mappings": [{"find": "messy value", "replace": "standard value"}]
    // If recipeType is "filter_bounds":
    //   "minVal": number (optional), "maxVal": number (optional)
    // If recipeType is "split_column":
    //   "delimiter": string, "newColNames": ["ColumnPart1", "ColumnPart2"]
    // If recipeType is "extract_datetime":
    //   "part": "year" | "month" | "day_of_week", "newColName": "string"
    // If recipeType is "smart_bucket":
    //   "thresholdCount": number, "otherValue": "Other"
    // If recipeType is "fill_custom":
    //   "fillValue": any
  }
}

Important Rules:
- Only suggest columns that exist in the columns list.
- Prioritize complex cleaning that is typical in real data, such as fixing messy values ($19,000 to 19000), parsing names or dynamic fields, or normalizing messy abbreviations.
- Output ONLY the raw, stringified JSON array. Do not use any markdown blocks like \`\`\`json. The output MUST be directly JSON-parsable.
`;

    const response = await client.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
    });

    let cleanedText = response.text || "[]";
    cleanedText = cleanedText.replace(/```json/g, "").replace(/```/g, "").trim();

    try {
      const suggested = JSON.parse(cleanedText);
      res.json({ suggested });
    } catch (parseErr) {
      console.error("JSON parsing of suggest-cleaning response failed. Text was:", cleanedText);
      res.status(500).json({ error: "Gemini did not return valid JSON for cleaning rules. Please try again." });
    }
  } catch (error: any) {
    console.error("Suggest-Cleaning API Error:", error);
    res.status(500).json({ error: error.message || "Internal server error during cleaning recommendation." });
  }
});

// Configure Vite or Static File Serving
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
    console.log(`Expert Data Analyst Server booting up successfully!`);
    console.log(`Port: ${PORT}`);
    console.log(`Host: 0.0.0.0`);
  });
}

startServer();
