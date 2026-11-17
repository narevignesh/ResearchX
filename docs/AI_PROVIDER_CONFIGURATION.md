# ResearchX AI Provider Configuration

ResearchX supports multiple commercial and open-source Large Language Model (LLM) backends, as well as a fully deterministic local academic fallback.

---

## Supported LLM Providers

| Provider | Provider Key in `.env` | Required Configuration | Default Model |
|---|---|---|---|
| **Google Gemini** | `gemini` | `GEMINI_API_KEY` | `gemini-1.5-flash` |
| **OpenAI** | `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| **Groq** | `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| **Ollama (Local)** | `ollama` | `OLLAMA_BASE_URL` | `mistral` / `llama3` |
| **Local Fallback** | `local` | *None (Built-in)* | Deterministic Synthesizer |

---

## 1. Configuring Google Gemini

1. Obtain an API key from [Google AI Studio](https://aistudio.google.com/).
2. Add to `.env`:
   ```ini
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=AIzaSy...your_gemini_key
   ```

---

## 2. Configuring OpenAI

1. Obtain an API key from the [OpenAI Platform](https://platform.openai.com/api-keys).
2. Add to `.env`:
   ```ini
   LLM_PROVIDER=openai
   OPENAI_API_KEY=sk-proj-...your_openai_key
   ```

---

## 3. Configuring Groq (Ultra-Fast Inference)

1. Obtain a free API key from [GroqCloud Console](https://console.groq.com/).
2. Add to `.env`:
   ```ini
   LLM_PROVIDER=groq
   GROQ_API_KEY=gsk_...your_groq_key
   ```

---

## 4. Configuring Ollama (Local Self-Hosted)

1. Install and start [Ollama](https://ollama.com/):
   ```bash
   ollama run mistral
   ```
2. Add to `.env`:
   ```ini
   LLM_PROVIDER=ollama
   OLLAMA_BASE_URL=http://localhost:11434
   ```

---

## 5. Autonomous Local Fallback Mode

If no external API keys are configured, ResearchX operates in **Local Fallback Mode**:
- Extracts structured sentences and key findings directly from document chunks using PyMuPDF and regular expressions.
- Employs deterministic template synthesizers to construct the 19-section individual summaries, 19-section combined synthesis, and 7-chapter literature reviews.
- Provides immediate answers without network latency or external API costs.
- Fully operational offline.
