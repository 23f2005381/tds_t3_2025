# """
# FastAPI Agent for LLM Code Deployment Project

# This server receives task requests from instructors, generates code using an LLM,
# deploys to GitHub Pages, and notifies the evaluation API.

# Workflow:
# 1. Receive POST request with task brief, checks, and attachments
# 2. Validate secret
# 3. Generate code using LLM (mocked in this version)
# 4. Create/update GitHub repository
# 5. Enable GitHub Pages
# 6. Push generated files
# 7. Ping evaluation API with repo details
# """

# import asyncio
# import base64
# import json
# import os
# from typing import Optional

# import httpx
# from fastapi import FastAPI, HTTPException, BackgroundTasks
# from pydantic import BaseModel, Field

# # ============================================================================
# # Constants and Configuration
# # ============================================================================

# GITHUB_API_URL = "https://api.github.com"
# PROJECT_SECRET = os.environ.get("PROJECT_SECRET", "")
# GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
# GITHUB_USERNAME = os.environ.get("GITHUB_USERNAME", "")

# # ============================================================================
# # Data Models
# # ============================================================================


# class Attachment(BaseModel):
#     """File attachment with name and data URI."""
#     name: str
#     url: str


# class TaskRequest(BaseModel):
#     """
#     Student task request from the evaluation system.
    
#     Fields:
#         email: Student email
#         secret: Student-provided secret for validation
#         task: Unique task ID
#         round: Round number (1 or 2)
#         nonce: Unique identifier to return in evaluation
#         brief: Description of what the app should do
#         checks: List of check descriptions/scripts
#         evaluation_url: Where to send completion notification
#         attachments: List of data URI attachments
#     """
#     email: str
#     secret: str
#     task: str
#     round: int
#     nonce: str
#     brief: str
#     checks: list[str] = Field(default_factory=list)
#     evaluation_url: str
#     attachments: list[Attachment] = Field(default_factory=list)


# class EvaluationPayload(BaseModel):
#     """Payload sent to evaluation_url on task completion."""
#     email: str
#     task: str
#     round: int
#     nonce: str
#     repo_url: str
#     commit_sha: str
#     pages_url: str


# # ============================================================================
# # FastAPI Application
# # ============================================================================

# app = FastAPI(
#     title="LLM Code Deployment Agent",
#     description="Receives task requests, generates code, deploys to GitHub Pages"
# )


# # ============================================================================
# # Core Functions
# # ============================================================================


# def validate_secret(request_secret: str) -> bool:
#     """
#     Validate the incoming request secret against PROJECT_SECRET.
    
#     Args:
#         request_secret: The secret provided in the request payload
        
#     Returns:
#         True if the secret matches, False otherwise
#     """
#     return request_secret == PROJECT_SECRET


# def write_code_with_llm(
#     round: int,
#     brief: str,
#     attachments: list[Attachment],
#     checks: list[str]
# ) -> list[dict]:
#     """
#     Generate code using LLM (mocked implementation).
    
#     This function serves as a placeholder for LLM integration.
#     In production, this would call an LLM API (Claude, GPT, etc.)
#     to generate code based on the brief and checks.
    
#     Args:
#         round: Current round (1 or 2)
#         brief: Task description
#         attachments: List of file attachments (data URIs)
#         checks: List of evaluation checks to satisfy
        
#     Returns:
#         List of file dictionaries with 'name' and 'content' (Base64 encoded)
#     """
#     files = []

#     if round == 1:
#         # Round 1: Create initial application
#         html_content = generate_html(brief, round, attachments)
#         readme_content = generate_readme(brief, checks, round, attachments)
        
#         html_encoded = base64.b64encode(html_content.encode()).decode()
#         readme_encoded = base64.b64encode(readme_content.encode()).decode()
        
#         files.append({"name": "index.html", "content": html_encoded})
#         files.append({"name": "README.md", "content": readme_encoded})
        
#         # Add LICENSE file
#         license_content = """MIT License

# Copyright (c) 2024 Student Developer

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE."""
#         license_encoded = base64.b64encode(license_content.encode()).decode()
#         files.append({"name": "LICENSE", "content": license_encoded})
        
#     elif round == 2:
#         # Round 2: Update application based on new brief
#         html_content = generate_html(brief, round, attachments)
#         readme_content = generate_readme(brief, checks, round, attachments)
        
#         html_encoded = base64.b64encode(html_content.encode()).decode()
#         readme_encoded = base64.b64encode(readme_content.encode()).decode()
        
#         files.append({"name": "index.html", "content": html_encoded})
#         files.append({"name": "README.md", "content": readme_encoded})

#     return files


# def generate_html(brief: str, round: int, attachments: list[Attachment]) -> str:
#     """Generate HTML content based on the task brief."""
#     escaped_brief = brief.replace('"', '\\"')
    
#     return f"""<!DOCTYPE html>
# <html lang="en">
# <head>
#     <meta charset="UTF-8">
#     <meta name="viewport" content="width=device-width, initial-scale=1.0">
#     <title>Generated Application - Round {round}</title>
#     <style>
#         body {{
#             font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
#             display: flex;
#             justify-content: center;
#             align-items: center;
#             min-height: 100vh;
#             margin: 0;
#             background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
#         }}
#         .container {{
#             max-width: 600px;
#             padding: 40px;
#             background: white;
#             border-radius: 12px;
#             box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
#             text-align: center;
#         }}
#         h1 {{
#             color: #333;
#             margin: 0 0 20px 0;
#             font-size: 28px;
#         }}
#         .brief {{
#             color: #666;
#             font-size: 16px;
#             line-height: 1.6;
#             margin: 20px 0;
#             padding: 15px;
#             background: #f8f8f8;
#             border-radius: 8px;
#             border-left: 4px solid #667eea;
#         }}
#         .badge {{
#             display: inline-block;
#             background: #667eea;
#             color: white;
#             padding: 8px 16px;
#             border-radius: 6px;
#             margin: 10px 5px;
#             font-size: 14px;
#             font-weight: 500;
#         }}
#         .round {{
#             background: #667eea;
#         }}
#         .success {{
#             background: #48bb78;
#             margin-top: 20px;
#         }}
#         .attachments {{
#             margin-top: 20px;
#             padding: 15px;
#             background: #f0f7ff;
#             border-radius: 8px;
#             text-align: left;
#         }}
#         .attachments h3 {{
#             margin: 0 0 10px 0;
#             color: #333;
#         }}
#         .attachment-item {{
#             color: #666;
#             font-size: 14px;
#             padding: 5px 0;
#         }}
#     </style>
# </head>
# <body>
#     <div class="container">
#         <h1>Generated Application</h1>
#         <div class="brief">
#             <strong>Task Brief:</strong><br>
#             {escaped_brief}
#         </div>
#         <div>
#             <span class="badge round">Round {round}</span>
#             <span class="badge success">✓ Deployed</span>
#         </div>
#         {f'<div class="attachments"><h3>Attachments:</h3>' + ''.join(f'<div class="attachment-item">📄 {att.name}</div>' for att in attachments) + '</div>' if attachments else ''}
#         <p style="color: #999; font-size: 12px; margin-top: 30px;">
#             Powered by LLM Code Deployment System
#         </p>
#     </div>
# </body>
# </html>"""


# def generate_readme(brief: str, checks: list[str], round: int, attachments: list[Attachment]) -> str:
#     """Generate professional README.md content."""
#     checks_md = "\n".join(f"- {check}" for check in checks) if checks else "- No specific checks"
#     attachments_md = "\n".join(f"- {att.name}: `{att.url[:50]}...`" for att in attachments) if attachments else "- None"
    
#     return f"""# Generated Application - Round {round}

# ## Summary

# This is an automatically generated application based on the following brief:

# > {brief}

# The application was created by an LLM-assisted code generation system and deployed to GitHub Pages for evaluation.

# ## Setup

# 1. Clone this repository
# 2. Open `index.html` in a web browser
# 3. The application will be available at the GitHub Pages URL

# ## Usage

# The application is a single-page application (SPA) that performs the tasks described in the brief above.

# ### Evaluation Checks

# The following checks will be performed during evaluation:

# {checks_md}

# ### Attachments

# The following attachments were provided for this task:

# {attachments_md}

# ## Code Explanation

# This application is generated dynamically and includes:

# - **index.html**: The main single-page application
# - **README.md**: This documentation
# - **LICENSE**: MIT License for open-source use

# ### Architecture

# - **Frontend**: HTML5 with inline CSS and JavaScript
# - **Styling**: Modern CSS with flexbox and gradients
# - **Accessibility**: Semantic HTML and responsive design
# - **Performance**: Optimized for quick load times

# ## License

# This project is licensed under the MIT License - see the LICENSE file for details.

# ---

# *Generated by LLM Code Deployment System on Round {round}*
# """


# async def create_github_repo(repo_name: str, github_token: str) -> str:
#     """
#     Create a new public GitHub repository with MIT license.
    
#     Args:
#         repo_name: Name for the new repository
#         github_token: GitHub personal access token
        
#     Returns:
#         The HTML URL of the created repository
        
#     Raises:
#         HTTPException: If repository creation fails
#     """
#     url = f"{GITHUB_API_URL}/user/repos"
#     headers = {
#         "Authorization": f"Bearer {github_token}",
#         "Accept": "application/vnd.github+json",
#         "X-GitHub-Api-Version": "2022-11-28",
#     }
#     payload = {
#         "name": repo_name,
#         "description": "Automatically generated by LLM Code Deployment System",
#         "private": False,
#         "auto_init": True,
#         "license_template": "mit",
#     }

#     async with httpx.AsyncClient() as client:
#         response = await client.post(url, json=payload, headers=headers)
        
#         if response.status_code != 201:
#             error_msg = response.text
#             try:
#                 error_data = response.json()
#                 error_msg = error_data.get("message", error_msg)
#             except:
#                 pass
#             raise HTTPException(
#                 status_code=response.status_code,
#                 detail=f"Failed to create GitHub repo: {error_msg}",
#             )
        
#         repo_data = response.json()
#         return repo_data["html_url"]


# async def push_files_to_repo(
#     repo_name: str,
#     files: list[dict],
#     github_token: str,
#     round: int,
#     latest_sha: Optional[str] = None,
# ) -> str:
#     """
#     Push generated files to the GitHub repository.
    
#     Uses the GitHub Contents API to create or update files.
#     For Round 2, fetches the existing SHA to perform updates.
    
#     Args:
#         repo_name: Name of the repository
#         files: List of files with 'name' and 'content' (Base64 encoded)
#         github_token: GitHub personal access token
#         round: Current round (1 or 2)
#         latest_sha: SHA of existing file for Round 2 updates
        
#     Returns:
#         The commit SHA of the push operation
        
#     Raises:
#         HTTPException: If push fails
#     """
#     headers = {
#         "Authorization": f"Bearer {github_token}",
#         "Accept": "application/vnd.github+json",
#         "X-GitHub-Api-Version": "2022-11-28",
#     }

#     latest_commit_sha = None

#     async with httpx.AsyncClient() as client:
#         for file in files:
#             file_name = file["name"]
#             file_content = file["content"]  # Already Base64 encoded

#             url = f"{GITHUB_API_URL}/repos/{GITHUB_USERNAME}/{repo_name}/contents/{file_name}"

#             # For Round 2, fetch the current SHA if not provided
#             sha_for_update = latest_sha
#             if round == 2 and not sha_for_update:
#                 try:
#                     get_response = await client.get(url, headers=headers)
#                     if get_response.status_code == 200:
#                         sha_for_update = get_response.json()["sha"]
#                 except:
#                     pass

#             payload = {
#                 "message": f"Update {file_name} - Round {round}",
#                 "content": file_content,
#                 "branch": "main",
#             }

#             if sha_for_update:
#                 payload["sha"] = sha_for_update

#             response = await client.put(url, json=payload, headers=headers)

#             if response.status_code not in [201, 200]:
#                 error_msg = response.text
#                 try:
#                     error_data = response.json()
#                     error_msg = error_data.get("message", error_msg)
#                 except:
#                     pass
#                 raise HTTPException(
#                     status_code=response.status_code,
#                     detail=f"Failed to push {file_name}: {error_msg}",
#                 )

#             response_data = response.json()
#             latest_commit_sha = response_data["commit"]["sha"]

#     return latest_commit_sha


# async def enable_github_pages(repo_name: str, github_token: str) -> str:
#     """
#     Enable GitHub Pages for the repository.
    
#     Enables deployment from the main branch root directory.
    
#     Args:
#         repo_name: Name of the repository
#         github_token: GitHub personal access token
        
#     Returns:
#         The GitHub Pages URL
        
#     Raises:
#         HTTPException: If enabling Pages fails
#     """
#     url = f"{GITHUB_API_URL}/repos/{GITHUB_USERNAME}/{repo_name}/pages"
#     headers = {
#         "Authorization": f"Bearer {github_token}",
#         "Accept": "application/vnd.github+json",
#         "X-GitHub-Api-Version": "2022-11-28",
#     }
#     payload = {
#         "source": {
#             "branch": "main",
#             "path": "/",
#         },
#     }

#     async with httpx.AsyncClient() as client:
#         response = await client.post(url, json=payload, headers=headers)

#         # GitHub Pages may already be enabled (409 Conflict)
#         if response.status_code not in [201, 409, 200]:
#             raise HTTPException(
#                 status_code=response.status_code,
#                 detail=f"Failed to enable GitHub Pages: {response.text}",
#             )

#         pages_url = f"https://{GITHUB_USERNAME}.github.io/{repo_name}/"
#         return pages_url


# async def ping_evaluation_api(
#     evaluation_url: str,
#     payload: dict,
#     max_retries: int = 4
# ) -> bool:
#     """
#     Send evaluation payload to the instructor's evaluation API.
    
#     Implements exponential backoff retry logic:
#     - Attempt 1: Immediate
#     - Attempt 2: Wait 1 second
#     - Attempt 3: Wait 2 seconds
#     - Attempt 4: Wait 4 seconds
    
#     Args:
#         evaluation_url: The evaluation endpoint URL
#         payload: JSON payload to send
#         max_retries: Maximum retry attempts (default 4)
        
#     Returns:
#         True if successful (HTTP 200), False otherwise
#     """
#     async with httpx.AsyncClient() as client:
#         for attempt in range(max_retries):
#             try:
#                 response = await client.post(
#                     evaluation_url,
#                     json=payload,
#                     timeout=30.0,
#                     headers={"Content-Type": "application/json"},
#                 )

#                 if response.status_code == 200:
#                     print(f"✓ Evaluation API pinged successfully on attempt {attempt + 1}")
#                     return True

#                 print(f"✗ Evaluation API returned status {response.status_code}")

#             except httpx.RequestError as e:
#                 print(f"✗ Request error on attempt {attempt + 1}: {e}")

#             # Exponential backoff: 1, 2, 4 seconds (attempt 0 has no delay)
#             if attempt < max_retries - 1:
#                 backoff_delay = 2 ** attempt
#                 print(f"⏳ Retrying in {backoff_delay} seconds...")
#                 await asyncio.sleep(backoff_delay)

#     print(f"✗ Failed to ping evaluation API after {max_retries} attempts")
#     return False


# # ============================================================================
# # API Endpoints
# # ============================================================================


# @app.post("/handle-task")
# async def handle_task(request: TaskRequest, background_tasks: BackgroundTasks):
#     """
#     Main endpoint for receiving task requests from the evaluation system.
    
#     Workflow:
#     1. Validate the secret (HTTP 401 if invalid)
#     2. Return HTTP 200 immediately to start the 10-minute timer
#     3. Process task asynchronously in the background:
#        - Round 1: Create repo, enable Pages, push files
#        - Round 2: Update existing repo
#        - Ping evaluation API with results
    
#     Args:
#         request: TaskRequest payload with task details
#         background_tasks: FastAPI background tasks for async work
        
#     Returns:
#         dict: Acknowledgment response
        
#     Raises:
#         HTTPException: HTTP 401 if secret validation fails
#     """
#     # Validate secret immediately
#     if not validate_secret(request.secret):
#         raise HTTPException(status_code=401, detail="Invalid secret")

#     # Schedule background processing
#     background_tasks.add_task(
#         process_task_background,
#         request=request,
#     )

#     # Return 200 immediately (starts the 10-minute timer)
#     return {
#         "status": "accepted",
#         "message": "Task received and processing in background",
#         "round": request.round,
#         "task": request.task,
#     }


# async def process_task_background(request: TaskRequest):
#     """
#     Background task processor for LLM code generation and deployment.
    
#     Handles the complete workflow asynchronously without blocking the HTTP response.
#     Safely handles all errors and attempts to notify the evaluation API.
#     """
#     try:
#         print(f"Processing task: {request.task}, Round: {request.round}")
        
#         # Generate code using LLM
#         files = write_code_with_llm(
#             round=request.round,
#             brief=request.brief,
#             attachments=request.attachments,
#             checks=request.checks,
#         )

#         # Construct repo name from task ID
#         repo_name = f"llm-{request.task.lower()}"
#         repo_url = None
#         pages_url = None
#         commit_sha = None

#         if request.round == 1:
#             # Round 1: Create new repository
#             print(f"Creating new repository: {repo_name}")
#             repo_url = await create_github_repo(repo_name, GITHUB_TOKEN)
            
#             print(f"Enabling GitHub Pages for {repo_name}")
#             pages_url = await enable_github_pages(repo_name, GITHUB_TOKEN)
            
#             print(f"Pushing files to {repo_name}")
#             commit_sha = await push_files_to_repo(
#                 repo_name, files, GITHUB_TOKEN, request.round
#             )

#         elif request.round == 2:
#             # Round 2: Update existing repository
#             repo_url = f"https://github.com/{GITHUB_USERNAME}/{repo_name}"
#             pages_url = f"https://{GITHUB_USERNAME}.github.io/{repo_name}/"
            
#             print(f"Updating repository: {repo_name}")
#             commit_sha = await push_files_to_repo(
#                 repo_name, files, GITHUB_TOKEN, request.round
#             )

#         # Construct evaluation payload
#         evaluation_payload = {
#             "email": request.email,
#             "task": request.task,
#             "round": request.round,
#             "nonce": request.nonce,
#             "repo_url": repo_url,
#             "commit_sha": commit_sha,
#             "pages_url": pages_url,
#         }

#         print(f"Pinging evaluation API: {request.evaluation_url}")
#         await ping_evaluation_api(request.evaluation_url, evaluation_payload)
        
#         print(f"✓ Task {request.task} Round {request.round} completed successfully")

#     except Exception as e:
#         print(f"✗ Error processing task {request.task}: {e}")
#         print(f"  This task will need manual review")


# @app.get("/health")
# async def health_check():
#     """
#     Health check endpoint for deployment verification.
    
#     Returns:
#         dict: Health status
#     """
#     return {
#         "status": "healthy",
#         "service": "LLM Code Deployment Agent",
#         "version": "1.0.0",
#     }


# @app.get("/")
# async def root():
#     """Root endpoint with API documentation."""
#     return {
#         "name": "LLM Code Deployment Agent",
#         "description": "Handles task requests, generates code, and deploys to GitHub Pages",
#         "endpoints": {
#             "POST /handle-task": "Submit a task request",
#             "GET /health": "Health check",
#         },
#         "documentation": "/docs",
#     }


# if __name__ == "__main__":
#     import uvicorn

#     uvicorn.run(
#         app,
#         host="0.0.0.0",
#         port=8000,
#         log_level="info"
#     )