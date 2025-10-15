"""
TDS Project: LLM-Powered Code Deployment System
FastAPI agent that receives task requests, generates code using LLM,
deploys to GitHub Pages, and notifies evaluation endpoint.

Environment Variables Required:
- PROJECT_SECRET: Secret from Google Form submission
- GITHUB_TOKEN: GitHub Personal Access Token with repo permissions
- GITHUB_USERNAME: Your GitHub username
- OPENAI_API_KEY: OpenAI API key (or ANTHROPIC_API_KEY for Claude)
"""

import os
import base64
import json
import time
import requests
import asyncio
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from contextlib import asynccontextmanager

# FastAPI and Pydantic imports
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# ==============================================================================
# 1. CONFIGURATION AND ENVIRONMENT SETUP
# ==============================================================================

PROJECT_SECRET = os.environ.get("PROJECT_SECRET")
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
GITHUB_USERNAME = os.environ.get("GITHUB_USERNAME")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# Validate critical environment variables
if not all([PROJECT_SECRET, GITHUB_TOKEN, GITHUB_USERNAME]):
    raise ValueError("Missing required environment variables: PROJECT_SECRET, GITHUB_TOKEN, GITHUB_USERNAME")

GITHUB_API_BASE = "https://api.github.com"

# ==============================================================================
# 2. PYDANTIC MODELS FOR DATA VALIDATION
# ==============================================================================

class Attachment(BaseModel):
    """Model for file attachments in task request."""
    name: str
    url: str

class TaskRequest(BaseModel):
    """Model for incoming POST request from instructor's server."""
    email: str = Field(..., description="Student email address")
    task: str = Field(..., description="Unique task identifier")
    round: int = Field(..., ge=1, le=2, description="Round number (1 or 2)")
    nonce: str = Field(..., description="Unique request identifier")
    secret: str = Field(..., description="Authentication secret")
    brief: str = Field(..., description="Task requirements and instructions")
    checks: List[str] = Field(..., description="Evaluation criteria")
    evaluation_url: str = Field(..., description="Endpoint to POST results")
    attachments: List[Attachment] = Field(default_factory=list, description="Task attachments")

class EvaluationPing(BaseModel):
    """Model for evaluation notification sent to instructor's server."""
    email: str
    task: str
    round: int
    nonce: str
    repo_url: str
    commit_sha: str
    pages_url: str

# ==============================================================================
# 3. GITHUB API UTILITY FUNCTIONS
# ==============================================================================

def _get_github_headers(token: str) -> Dict[str, str]:
    """Generate standard headers for GitHub API requests."""
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github.v3+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

def _get_github_username(token: str) -> str:
    """Fetch authenticated GitHub username from token."""
    headers = _get_github_headers(token)
    try:
        response = requests.get(f"{GITHUB_API_BASE}/user", headers=headers, timeout=10)
        response.raise_for_status()
        return response.json()['login']
    except Exception as e:
        print(f"Error fetching GitHub username: {e}")
        return GITHUB_USERNAME or "unknown-user"

def _create_repo(repo_name: str, token: str) -> Dict[str, Any]:
    """Create a new public GitHub repository with MIT license."""
    headers = _get_github_headers(token)
    url = f"{GITHUB_API_BASE}/user/repos"
    
    payload = {
        "name": repo_name,
        "description": f"TDS Project: Auto-generated application for task {repo_name}",
        "private": False,
        "auto_init": True,
        "license_template": "mit",
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        
        if response.status_code == 201:
            repo_data = response.json()
            print(f"✓ Repository '{repo_name}' created successfully")
            return repo_data
        
        raise Exception(f"Unexpected status code: {response.status_code}")
    
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 422:
            print(f"✓ Repository '{repo_name}' already exists (Round 2), continuing...")
            return {"name": repo_name, "html_url": f"https://github.com/{GITHUB_USERNAME}/{repo_name}"}
        print(f"HTTP Error creating repository: {e.response.text}")
        raise
    except Exception as e:
        print(f"Error creating repository: {e}")
        raise

def _enable_pages(owner: str, repo_name: str, token: str) -> bool:
    """Enable GitHub Pages for the repository."""
    headers = _get_github_headers(token)
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo_name}/pages"
    
    payload = {
        "source": {
            "branch": "main",
            "path": "/"
        }
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        
        if response.status_code == 201:
            print(f"✓ GitHub Pages enabled for '{repo_name}'")
            return True
        
        return True
    
    except requests.exceptions.HTTPError as e:
        if e.response.status_code in [409, 400]:
            print(f"✓ GitHub Pages already enabled for '{repo_name}'")
            return True
        print(f"Warning: Error enabling Pages (continuing anyway): {e.response.text}")
        return True
    except Exception as e:
        print(f"Error enabling GitHub Pages: {e}")
        return False

def _get_file_sha(owner: str, repo_name: str, path: str, token: str) -> Optional[str]:
    """Retrieve SHA hash of existing file (needed for updates in Round 2)."""
    headers = _get_github_headers(token)
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo_name}/contents/{path}"
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        if response.status_code == 200:
            return response.json().get('sha')
        
        return None
    
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            return None
        print(f"Error fetching SHA for '{path}': {e.response.text}")
        return None
    except Exception as e:
        print(f"Error fetching file SHA: {e}")
        return None

def _get_existing_code(owner: str, repo_name: str, token: str) -> Optional[str]:
    """Retrieve existing index.html content for Round 2 modifications."""
    headers = _get_github_headers(token)
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo_name}/contents/index.html"
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        if response.status_code == 200:
            content_b64 = response.json().get('content', '')
            # GitHub returns base64 with newlines, need to clean
            content_b64 = content_b64.replace('\n', '')
            existing_html = base64.b64decode(content_b64).decode('utf-8')
            print(f"✓ Retrieved existing code ({len(existing_html)} chars)")
            return existing_html
        
        return None
    
    except Exception as e:
        print(f"Could not retrieve existing code: {e}")
        return None

def _push_file_content(owner: str, repo_name: str, path: str, content_b64: str, 
                       commit_message: str, token: str, sha: Optional[str] = None) -> str:
    """Push or update file content to GitHub repository."""
    headers = _get_github_headers(token)
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo_name}/contents/{path}"
    
    payload = {
        "message": commit_message,
        "content": content_b64,
    }
    
    if sha:
        payload["sha"] = sha
    
    try:
        response = requests.put(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        
        if response.status_code in [200, 201]:
            commit_sha = response.json()['commit']['sha']
            print(f"✓ File '{path}' committed successfully")
            return commit_sha
        
        raise Exception(f"Unexpected status code: {response.status_code}")
    
    except Exception as e:
        print(f"Error pushing file '{path}': {e}")
        raise

# ==============================================================================
# 4. LLM CODE GENERATION
# ==============================================================================

def _llm_generate_code(task_id: str, brief: str, checks: List[str],
                       attachments: List[Attachment], is_round_two: bool = False,
                       existing_code: Optional[str] = None) -> Dict[str, str]:
    """Generate application code using OpenAI GPT-4."""
    
    if not OPENAI_API_KEY:
        print("Warning: OPENAI_API_KEY not set, using placeholder code")
        return _generate_placeholder_code(task_id, brief, is_round_two)
    
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        attachments_info = "\n".join([f"- {att.name}" for att in attachments]) if attachments else "None"
        checks_info = "\n".join([f"- {check}" for check in checks])
        
        # IMPROVED: Build comprehensive existing code section for Round 2
        if is_round_two and existing_code:
            # Truncate if too long, but show enough context
            code_preview = existing_code if len(existing_code) < 3000 else existing_code[:3000] + "\n... [truncated] ..."
            
            existing_code_section = f"""

{'='*70}
CRITICAL: EXISTING CODE FROM ROUND 1 (YOU MUST PRESERVE ALL FEATURES)
{'='*70}

The following is the COMPLETE working code from Round 1. Your task is to:
1. START with this exact code as your base
2. ADD new features requested in the brief
3. KEEP every existing button, element, and functionality
4. DO NOT remove or replace any existing features
5. Only ENHANCE and EXTEND the existing code

EXISTING HTML CODE:
{code_preview}

{'='*70}
MODIFICATION RULES
{'='*70}
- If the code has increment + decrement buttons → Keep BOTH + add new features
- If the code has specific element IDs → Preserve ALL IDs + add new ones  
- If the code has styling → Keep existing styles + enhance them
- Your output MUST be larger/equal in features, never smaller

"""
        else:
            existing_code_section = ""
        
        # IMPROVED: Different prompt structure for Round 1 vs Round 2
        if is_round_two:
            task_instruction = f"""You are modifying EXISTING code. The user has provided working code from Round 1 above.

YOUR TASK: Enhance the existing code by adding the features described in the brief below, while keeping ALL existing functionality intact.

BRIEF (New features to ADD): {brief}
"""
        else:
            task_instruction = f"""You are creating NEW code from scratch.

BRIEF: {brief}
"""
        
        prompt = f"""You are an expert web developer.

{task_instruction}

TASK ID: {task_id}

{existing_code_section}

REQUIREMENTS (must pass these automated checks):
{checks_info}

ATTACHMENTS AVAILABLE:
{attachments_info}

INSTRUCTIONS:
1. {"MODIFY the existing HTML code above - add new features while preserving all existing ones" if is_round_two else "Generate complete index.html with inline CSS and JavaScript"}
2. Use Bootstrap 5 from jsdelivr CDN  
3. {"Ensure ALL existing DOM elements remain + add new required elements" if is_round_two else "Implement all required DOM elements specified in checks"}
4. Handle data from attachments if provided (decode data URIs)
5. Include error handling and loading states
6. Make the UI professional and responsive
7. Add comments explaining key functionality

{"🚨 CRITICAL REMINDER: The existing code works perfectly. Your job is to ADD features, not rebuild from scratch. Preserve every existing button, element, and function." if is_round_two else ""}

OUTPUT FORMAT:
Provide two files:

FILE: index.html
[{"Modified HTML with ALL existing features PLUS new additions" if is_round_two else "Complete new HTML"}] 

FILE: README.md
[Professional README describing setup, usage, and {"all features (existing + new)" if is_round_two else "features"}]

Generate the {"enhanced" if is_round_two else "new"} code now:"""

        # IMPROVED: Different system prompt for Round 2
        system_prompt = (
            "You are an expert web developer who PRESERVES existing functionality when modifying code. "
            "When given existing code, you MUST keep ALL its features and only ADD new ones. "
            "Removing or replacing existing features is strictly forbidden."
        ) if is_round_two else (
            "You are an expert web developer who generates clean, well-documented, production-ready code."
        )

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            max_tokens=4000,
            temperature=0.5 if is_round_two else 0.7,  # Lower temperature for Round 2 = more conservative
        )
        
        generated_text = response.choices[0].message.content
        print(f"✓ LLM generated {len(generated_text)} characters of code")
        
        # Debug output
        print("\n" + "="*60)
        print("DEBUG: LLM OUTPUT (first 1000 chars)")
        print("="*60)
        print(generated_text[:1000])
        print("="*60 + "\n")
        
        files = _parse_llm_output(generated_text)
        
        if "index.html" not in files or "README.md" not in files:
            print("Warning: LLM output missing files, using fallback")
            return _generate_placeholder_code(task_id, brief, is_round_two)
        
        # ADDED: Validation for Round 2 - check if new HTML is suspiciously smaller
        if is_round_two and existing_code:
            new_html = base64.b64decode(files["index.html"]).decode('utf-8')
            if len(new_html) < len(existing_code) * 0.8:  # New code is <80% of original
                print(f"⚠️  WARNING: Round 2 code is smaller than original ({len(new_html)} vs {len(existing_code)} chars)")
                print("⚠️  This suggests LLM may have removed features. Consider manual review.")
        
        return files
    
    except Exception as e:
        print(f"Error generating code with LLM: {e}")
        import traceback
        traceback.print_exc()
        print("Falling back to placeholder code")
        return _generate_placeholder_code(task_id, brief, is_round_two)

def _parse_llm_output(generated_text: str) -> Dict[str, str]:
    """Parse LLM output to extract file contents with multiple fallback strategies."""
    import re
    files = {}
    
    # Strategy 1: Try to find code blocks with language markers
    # Use {3} to represent three backticks instead of literal ```
    code_pattern = r'`{3}(\w+)\s*\n(.*?)\n`{3}'
    matches = re.findall(code_pattern, generated_text, re.DOTALL | re.IGNORECASE)
    
    for lang, content in matches:
        lang_lower = lang.lower()
        if lang_lower == 'html':
            files["index.html"] = base64.b64encode(content.strip().encode('utf-8')).decode('utf-8')
            print(f"✓ Extracted index.html ({len(content)} chars) using code block")
        elif lang_lower in ['markdown', 'md']:
            files["README.md"] = base64.b64encode(content.strip().encode('utf-8')).decode('utf-8')
            print(f"✓ Extracted README.md ({len(content)} chars) using code block")
    
    # Strategy 2: If no code blocks found, look for raw HTML
    if "index.html" not in files:
        html_pattern = r'<!DOCTYPE html>.*?</html>'
        html_match = re.search(html_pattern, generated_text, re.DOTALL | re.IGNORECASE)
        if html_match:
            html_content = html_match.group(0)
            files["index.html"] = base64.b64encode(html_content.encode('utf-8')).decode('utf-8')
            print(f"✓ Extracted index.html ({len(html_content)} chars) using DOCTYPE pattern")
    
    # Strategy 3: Look for markdown headings
    if "README.md" not in files:
        # Check if there's markdown content (lines starting with #)
        readme_lines = [line for line in generated_text.split('\n') if line.strip().startswith('#')]
        if readme_lines:
            # Extract section from first heading onwards
            first_heading_pos = generated_text.find(readme_lines[0])
            readme_content = generated_text[first_heading_pos:].strip()
            # Clean up if it's after HTML content
            if '</html>' in readme_content:
                readme_content = readme_content.split('</html>')[-1].strip()
            files["README.md"] = base64.b64encode(readme_content.encode('utf-8')).decode('utf-8')
            print(f"✓ Extracted README.md ({len(readme_content)} chars) using heading pattern")
    
    # Strategy 4: Split by FILE markers if present
    if "index.html" not in files or "README.md" not in files:
        parts = re.split(r'FILE:\s*(index\.html|README\.md)', generated_text, flags=re.IGNORECASE)
        if len(parts) > 1:
            for i in range(1, len(parts), 2):
                if i+1 >= len(parts):
                    break
                filename = parts[i].strip()
                content = parts[i+1].strip()
                # Clean up code blocks using {3} notation
                content = re.sub(r'`{3}\w*\n', '', content)
                content = re.sub(r'\n`{3}', '', content)
                
                if 'index.html' in filename.lower() and "index.html" not in files:
                    files["index.html"] = base64.b64encode(content.encode('utf-8')).decode('utf-8')
                    print(f"✓ Extracted index.html ({len(content)} chars) using FILE marker")
                elif 'readme' in filename.lower() and "README.md" not in files:
                    files["README.md"] = base64.b64encode(content.encode('utf-8')).decode('utf-8')
                    print(f"✓ Extracted README.md ({len(content)} chars) using FILE marker")
    
    # Final fallback: Use placeholder if extraction failed
    if "index.html" not in files or "README.md" not in files:
        print(f"⚠ Parser could not extract files. Found: {list(files.keys())}")
        print(f"⚠ LLM output preview (first 500 chars):\n{generated_text[:500]}")
        fallback = _generate_placeholder_code("parsed-fallback", "LLM output incomplete", False)
        for filename, content in fallback.items():
            if filename not in files:
                files[filename] = content
                print(f"⚠ Using fallback for {filename}")
    
    return files


def _generate_placeholder_code(task_id: str, brief: str, is_round_two: bool) -> Dict[str, str]:
    """Generate placeholder code when LLM is unavailable."""
    
    round_text = "Round 2" if is_round_two else "Round 1"
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{task_id} - {round_text}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body>
    <div class="container mt-5">
        <h1 class="text-center">TDS Project: {task_id}</h1>
        <div class="alert alert-info mt-4">
            <h4>{round_text} Completed</h4>
            <p><strong>Task Brief:</strong> {brief}</p>
            <p class="mb-0"><em>This is a placeholder implementation. Integrate LLM for full functionality.</em></p>
        </div>
    </div>
</body>
</html>"""
    
    readme_content = f"""# TDS Project: {task_id}

## Description
Auto-generated application for TDS LLM Code Deployment project - {round_text}.

**Task Brief:** {brief}

## Setup
1. Clone this repository
2. Open `index.html` in a web browser

## Usage
This is a {round_text} implementation deployed to GitHub Pages.

## Technical Details
- Framework: Vanilla JavaScript with Bootstrap 5
- Deployment: GitHub Pages
- Generation: Automated via FastAPI agent

## License
MIT License - See LICENSE file for details.
"""
    
    return {
        "index.html": base64.b64encode(html_content.encode('utf-8')).decode('utf-8'),
        "README.md": base64.b64encode(readme_content.encode('utf-8')).decode('utf-8')
    }

# ==============================================================================
# 5. EVALUATION NOTIFICATION
# ==============================================================================

def _send_evaluation_ping(payload: EvaluationPing, evaluation_url: str, max_retries: int = 5) -> bool:
    """Send evaluation notification with exponential backoff retry."""
    
    for attempt in range(max_retries):
        try:
            response = requests.post(
                evaluation_url,
                json=payload.model_dump(),
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            
            if response.status_code == 200:
                print(f"✓ Evaluation ping successful on attempt {attempt + 1}")
                return True
            
            print(f"Attempt {attempt + 1} returned status {response.status_code}: {response.text}")
        
        except Exception as e:
            print(f"Attempt {attempt + 1} failed with error: {e}")
        
        if attempt < max_retries - 1:
            delay = 2 ** attempt
            print(f"Retrying in {delay} seconds...")
            time.sleep(delay)
    
    print(f"✗ All {max_retries} retry attempts exhausted")
    return False

# ==============================================================================
# 6. BACKGROUND PROCESSING FUNCTIONS
# ==============================================================================

async def _process_round_1(data: TaskRequest, repo_name: str, owner: str, token: str):
    """Background task to process Round 1."""
    start_time = datetime.now()
    print(f"\n{'='*60}")
    print(f"PROCESSING ROUND 1: {data.task}")
    print(f"{'='*60}")
    
    try:
        # Create repository
        print("\n[1/6] Creating GitHub repository...")
        repo_details = _create_repo(repo_name, token)
        repo_url = repo_details.get('html_url', f"https://github.com/{owner}/{repo_name}")
        
        # Enable GitHub Pages
        print("\n[2/6] Enabling GitHub Pages...")
        _enable_pages(owner, repo_name, token)
        pages_url = f"https://{owner}.github.io/{repo_name}/"
        
        # Generate code
        print("\n[3/6] Generating code with LLM...")
        files_to_push = _llm_generate_code(data.task, data.brief, data.checks, data.attachments, is_round_two=False)
        
        # Push files
        # Step 4: Push Generated Files
        print("\n[4/6] Pushing files to repository...")
        latest_commit_sha = ""
        
        # Add .nojekyll file to disable Jekyll processing
        nojekyll_content = base64.b64encode(b'').decode('utf-8')
        _push_file_content(owner, repo_name, '.nojekyll', nojekyll_content, 
                        'Add .nojekyll to disable Jekyll', token)
        
        for path, content_b64 in files_to_push.items():
            sha = _get_file_sha(owner, repo_name, path, token)
            commit_msg = f"R1: Add {path} for task {data.task}"
            latest_commit_sha = _push_file_content(owner, repo_name, path, content_b64, commit_msg, token, sha)
        
        # Wait for deployment
        print("\n[5/6] Waiting for GitHub Pages deployment...")
        time.sleep(15)
        
        # Send evaluation ping
        print("\n[6/6] Sending evaluation notification...")
        ping_payload = EvaluationPing(
            email=data.email,
            task=data.task,
            round=data.round,
            nonce=data.nonce,
            repo_url=repo_url,
            commit_sha=latest_commit_sha,
            pages_url=pages_url
        )
        success = _send_evaluation_ping(ping_payload, data.evaluation_url)
        
        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"\n{'='*60}")
        print(f"ROUND 1 COMPLETE in {elapsed:.1f}s")
        print(f"Repository: {repo_url}")
        print(f"Pages URL: {pages_url}")
        print(f"Evaluation Ping: {'SUCCESS' if success else 'FAILED'}")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"ERROR in Round 1 processing: {e}")
        import traceback
        traceback.print_exc()

async def _process_round_2(data: TaskRequest, repo_name: str, owner: str, token: str):
    """Background task to process Round 2."""
    start_time = datetime.now()
    print(f"\n{'='*60}")
    print(f"PROCESSING ROUND 2: {data.task}")
    print(f"{'='*60}")
    
    try:
        repo_url = f"https://github.com/{owner}/{repo_name}"
        pages_url = f"https://{owner}.github.io/{repo_name}/"
        
        # Get existing code for context
        print("\n[1/5] Fetching existing code...")
        existing_html = _get_existing_code(owner, repo_name, token)
        
        # Generate modified code
        print("\n[2/5] Generating modifications with LLM...")
        files_to_modify = _llm_generate_code(
            data.task, 
            data.brief, 
            data.checks, 
            data.attachments, 
            is_round_two=True,
            existing_code=existing_html
        )
        
        # Push modified files
        print("\n[3/5] Pushing updated files to repository...")
        latest_commit_sha = ""
        for path, content_b64 in files_to_modify.items():
            sha = _get_file_sha(owner, repo_name, path, token)
            if not sha:
                print(f"Warning: '{path}' not found, creating new file...")
            commit_msg = f"R2: Update {path} for task {data.task}"
            latest_commit_sha = _push_file_content(owner, repo_name, path, content_b64, commit_msg, token, sha)
        
        # Wait for redeployment
        print("\n[4/5] Waiting for GitHub Pages redeployment...")
        time.sleep(15)
        
        # Send evaluation ping
        print("\n[5/5] Sending evaluation notification...")
        ping_payload = EvaluationPing(
            email=data.email,
            task=data.task,
            round=data.round,
            nonce=data.nonce,
            repo_url=repo_url,
            commit_sha=latest_commit_sha,
            pages_url=pages_url
        )
        success = _send_evaluation_ping(ping_payload, data.evaluation_url)
        
        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"\n{'='*60}")
        print(f"ROUND 2 COMPLETE in {elapsed:.1f}s")
        print(f"Repository: {repo_url}")
        print(f"Pages URL: {pages_url}")
        print(f"Evaluation Ping: {'SUCCESS' if success else 'FAILED'}")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"ERROR in Round 2 processing: {e}")
        import traceback
        traceback.print_exc()

# ==============================================================================
# 7. FASTAPI APPLICATION AND ENDPOINTS
# ==============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    print("\n" + "="*70)
    print("TDS LLM CODE DEPLOYMENT AGENT STARTED")
    print("="*70)
    print(f"GitHub Username: {GITHUB_USERNAME}")
    print(f"GitHub Token: {'✓ Configured' if GITHUB_TOKEN else '✗ MISSING'}")
    print(f"Project Secret: {'✓ Configured' if PROJECT_SECRET else '✗ MISSING'}")
    print(f"OpenAI API Key: {'✓ Configured' if OPENAI_API_KEY else '✗ MISSING (using placeholders)'}")
    print("="*70 + "\n")
    yield
    print("Shutting down TDS LLM Code Deployment Agent")

app = FastAPI(
    title="TDS LLM Code Deployment Agent",
    description="Automated code generation and GitHub Pages deployment system",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
async def root():
    """Health check endpoint - MUST return HTTP 200."""
    return {
        "service": "TDS LLM Code Deployment Agent",
        "status": "operational",
        "version": "1.0.0",
        "github_username": GITHUB_USERNAME,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Detailed health check endpoint."""
    return {
        "status": "healthy",
        "environment": {
            "project_secret": "configured" if PROJECT_SECRET else "missing",
            "github_token": "configured" if GITHUB_TOKEN else "missing",
            "github_username": GITHUB_USERNAME if GITHUB_USERNAME else "missing",
            "openai_api_key": "configured" if OPENAI_API_KEY else "missing"
        },
        "timestamp": datetime.now().isoformat()
    }

@app.post("/handle_task")
async def handle_task(data: TaskRequest, background_tasks: BackgroundTasks):
    """
    PRIMARY ENDPOINT - Receives task requests from IITM TDS Server.
    
    CRITICAL: Returns IMMEDIATE HTTP 200, then processes in background.
    This ensures instructors get instant confirmation.
    
    Workflow:
    1. Validate secret
    2. Return HTTP 200 immediately
    3. Process GitHub operations in background
    4. Send evaluation ping when complete
    """
    
    request_start = datetime.now()
    
    # Validate environment
    if not all([PROJECT_SECRET, GITHUB_TOKEN, GITHUB_USERNAME]):
        print("ERROR: Missing required environment variables")
        raise HTTPException(
            status_code=500,
            detail="Server misconfiguration: Missing environment variables"
        )
    
    # Validate secret
    if data.secret != PROJECT_SECRET:
        print(f"ERROR: Invalid secret provided for email {data.email}")
        raise HTTPException(status_code=401, detail="Invalid secret")
    
    # Validate round
    if data.round not in [1, 2]:
        raise HTTPException(status_code=400, detail="Invalid round number (must be 1 or 2)")
    
    # Determine repository name (SAME for both rounds)
    repo_name = f"tds-project-{data.task}"
    owner = GITHUB_USERNAME or _get_github_username(GITHUB_TOKEN)
    
    # Log request
    print(f"\n{'='*70}")
    print(f"✓ RECEIVED REQUEST: Round {data.round} for {data.email}")
    print(f"Task: {data.task}")
    print(f"Repository: {repo_name}")
    print(f"Brief: {data.brief[:100]}...")
    print(f"{'='*70}")
    
    # Schedule background processing
    if data.round == 1:
        background_tasks.add_task(_process_round_1, data, repo_name, owner, GITHUB_TOKEN)
        message = f"Round 1 request accepted and queued for processing"
    else:
        background_tasks.add_task(_process_round_2, data, repo_name, owner, GITHUB_TOKEN)
        message = f"Round 2 modification request accepted and queued for processing"
    
    # RETURN IMMEDIATE HTTP 200
    return {
        "status": "accepted",
        "message": message,
        "task": data.task,
        "round": data.round,
        "email": data.email,
        "repo_name": repo_name,
        "expected_repo_url": f"https://github.com/{owner}/{repo_name}",
        "expected_pages_url": f"https://{owner}.github.io/{repo_name}/",
        "timestamp": request_start.isoformat(),
        "note": "Processing in background. Check logs for completion status."
    }

# ==============================================================================
# 8. RUN SERVER
# ==============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
