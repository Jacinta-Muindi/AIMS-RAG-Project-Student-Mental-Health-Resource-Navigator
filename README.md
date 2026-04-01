---
title: AIMS Mental Health Navigator
emoji: 🧠
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# AIMS Mental Health Resource Navigator

A RAG-powered chatbot that helps AIMS students navigate mental health resources.

## Features
- Chat with the preloaded AIMS Student Wellness Handbook
- Upload your own PDF or index a URL, then ask questions
- Voice input (microphone) + 🔊 text-to-speech responses
- Safety filter for crisis and restricted medical queries

## Stack
- **LLM:** Groq · Llama 3.3 70B
- **Embeddings:** sentence-transformers · all-MiniLM-L6-v2
- **Vector store:** FAISS
- **TTS:** gTTS · **STT:** SpeechRecognition (Google)
- **Web framework:** Flask

> ⚠️ This is a student project prototype. Always seek professional support when needed.
