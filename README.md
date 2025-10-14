---
title: Tds T3 2025
emoji: 💻
colorFrom: yellow
colorTo: pink
sdk: docker
pinned: false
license: mit
short_description: an agentic application—a server that uses a Large Language M

title: TDS Project LLM Code Deployment
emoji: 🤖
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# TDS Project: LLM-Powered Code Deployment System

FastAPI application that receives task requests, generates code using LLM, and deploys to GitHub Pages.

## Features

- ✅ Accepts JSON task requests from IITM TDS Server
- ✅ Generates code using OpenAI GPT-4
- ✅ Creates GitHub repositories automatically
- ✅ Deploys to GitHub Pages
- ✅ Handles Round 1 (initial build) and Round 2 (modifications)
- ✅ Sends evaluation notifications

## API Endpoints

- `GET /` - Health check
- `GET /health` - Detailed health status
- `POST /handle_task` - Main endpoint for task processing

## Environment Variables Required

Set these in Hugging Face Space Settings → Repository secrets:

- `PROJECT_SECRET` - Your secret from Google Form
- `GITHUB_TOKEN` - GitHub Personal Access Token
- `GITHUB_USERNAME` - Your GitHub username
- `OPENAI_API_KEY` - OpenAI API key

## Usage

Send POST request to:
https://huggingface.co/spaces/SubratHanuman/tds_t3_2025/handle_task


With JSON payload containing task details.

## Deployment

This Space automatically rebuilds when you push code changes.
