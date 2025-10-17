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
from tds_t3_2025.src._llm_generate_code_hybrid import _llm_generate_code_hybrid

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
        "auto_init": False,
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
    if not content_b64:
        raise ValueError(f"Empty content for file: {path}")
    try:
        # Test decode to ensure it's valid base64
        test_decode = base64.b64decode(content_b64)
        content_size = len(test_decode)
        
        # GitHub API limit is 1MB for direct content uploads
        if content_size > 1_000_000:
            raise ValueError(f"File {path} too large: {content_size} bytes (max 1MB)")
        
        print(f"  Pushing {path} ({content_size} bytes)")
    except Exception as e:
        raise ValueError(f"Invalid base64 content for {path}: {e}")
    payload = {
        "message": commit_message,
        "content": content_b64,
    }
    
    if sha:
        payload["sha"] = sha
    
    try:
        response = requests.put(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        
        commit_info = response.json()
        latest_sha = commit_info.get("commit", {}).get("sha", "")
        print(f"✓ File '{path}' {'updated' if sha else 'created'} successfully")
        
        return latest_sha
    
    except requests.exceptions.HTTPError as e:
        # Enhanced error reporting for 422
        if e.response.status_code == 422:
            error_detail = e.response.json() if e.response.text else {}
            print(f"❌ GitHub rejected {path}:")
            print(f"   Status: 422 Unprocessable Entity")
            print(f"   Error: {error_detail}")
            print(f"   Content length: {len(content_b64)} chars")
            print(f"   First 100 chars: {content_b64[:100]}")
            raise ValueError(f"GitHub rejected {path}: {error_detail.get('message', 'Invalid content')}")
        else:
            raise

# ==============================================================================
# 4. LLM CODE GENERATION
# ==============================================================================

# def _llm_generate_code(task_id: str, brief: str, checks: List[str],
#                        attachments: List[Attachment], is_round_two: bool = False,
#                        existing_code: Optional[str] = None) -> Dict[str, str]:
#     """Generate application code using OpenAI GPT-4 with Vision Support"""
#     if not OPENAI_API_KEY:
#         raise ValueError("OPENAI_API_KEY not configured. Cannot generate code.")
    
#     try:
#         from openai import OpenAI
#         client = OpenAI(api_key=OPENAI_API_KEY)
        
#         checks_info = "\n".join([f"- {check}" for check in checks])
        
#         # ====================================================================
#         # COMPREHENSIVE ATTACHMENT PROCESSING WITH GRACEFUL ERROR HANDLING
#         # ====================================================================
#         attachment_content = []
#         attachment_descriptions = []
        
#         for att in attachments:
#             file_ext = att.name.split('.')[-1].lower() if '.' in att.name else ''
#             attachment_descriptions.append(f"- {att.name} (type: {file_ext})")
            
#             try:
#                 # ============================================================
#                 # IMAGE FILES: .png, .jpg, .jpeg, .gif, .webp
#                 # ============================================================
#                 if att.url.startswith('data:image/'):
#                     try:
#                         # Validate image before sending to GPT
#                         if ',' not in att.url:
#                             raise ValueError("Invalid data URI format")
                        
#                         header, data_part = att.url.split(',', 1)
#                         img_bytes = base64.b64decode(data_part)
                        
#                         # Check if image is too small (likely corrupt)
#                         if len(img_bytes) < 100:
#                             print(f"⚠️  Skipped tiny image: {att.name} ({len(img_bytes)} bytes)")
#                             attachment_content.append({
#                                 "type": "text",
#                                 "text": f"IMAGE: {att.name} - Display using <img src=\"{att.url}\" alt=\"{att.name}\">"
#                             })
#                             continue
                        
#                         # Try to validate with PIL (if available)
#                         try:
#                             from PIL import Image
#                             import io
#                             img = Image.open(io.BytesIO(img_bytes))
                            
#                             # Check minimum dimensions for GPT Vision
#                             if img.width < 20 or img.height < 20:
#                                 print(f"⚠️  Image too small for GPT Vision: {att.name} ({img.width}x{img.height})")
#                                 attachment_content.append({
#                                     "type": "text",
#                                     "text": f"IMAGE: {att.name} ({img.width}x{img.height}px) - Display in HTML with <img src=\"{att.url}\">"
#                                 })
#                             else:
#                                 # Image is valid and large enough
#                                 attachment_content.append({
#                                     "type": "image_url",
#                                     "image_url": {
#                                         "url": att.url,
#                                         "detail": "high"
#                                     }
#                                 })
#                                 print(f"✓ Added image: {att.name} ({img.width}x{img.height})")
                        
#                         except ImportError:
#                             # PIL not available - accept image without validation
#                             attachment_content.append({
#                                 "type": "image_url",
#                                 "image_url": {"url": att.url, "detail": "high"}
#                             })
#                             print(f"✓ Added image (unchecked): {att.name}")
                    
#                     except Exception as img_error:
#                         print(f"⚠️  Image processing error for {att.name}: {img_error}")
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"IMAGE FILE: {att.name} - Display in HTML using <img src=\"{att.url}\">"
#                         })
                
#                 # ============================================================
#                 # CSV FILES: Parse and format
#                 # ============================================================
#                 elif file_ext == 'csv' or att.url.startswith('data:text/csv'):
#                     try:
#                         decoded = _decode_data_uri(att.url)
                        
#                         if not decoded:
#                             raise ValueError("Failed to decode CSV data URI")
                        
#                         # Parse CSV to show structure
#                         import csv
#                         import io
                        
#                         csv_reader = csv.reader(io.StringIO(decoded))
#                         rows = list(csv_reader)
                        
#                         if not rows:
#                             raise ValueError("CSV file is empty")
                        
#                         headers = rows[0] if rows else []
#                         sample_rows = rows[1:6] if len(rows) > 1 else []
                        
#                         csv_preview = f"""CSV FILE: {att.name}

#                         Headers: {', '.join(headers)}
#                         Rows: {len(rows) - 1 if len(rows) > 0 else 0}

#                         Sample data (first 5 rows):
#                         {chr(10).join([','.join(row) for row in sample_rows])}

#                         Full CSV data (first 5000 chars):

# {decoded[:5000]}
# """
#                         attachment_content.append({
#                             "type": "text",
#                             "text": csv_preview
#                         })
#                         print(f"✓ Parsed CSV: {att.name} ({len(rows)} rows)")
                    
#                     except Exception as csv_error:
#                         print(f"⚠️  CSV parsing error for {att.name}: {csv_error}")
#                         # Fallback: Send raw content
#                         try:
#                             decoded = _decode_data_uri(att.url)
#                             attachment_content.append({
#                                 "type": "text",
#                                 "text": f"CSV FILE: {att.name} (raw content)\n``````"
#                             })
#                         except:
#                             attachment_content.append({
#                                 "type": "text",
#                                 "text": f"CSV FILE: {att.name} - Failed to process, display as table in HTML"
#                             })
                
#                 # ============================================================
#                 # JSON FILES: Parse and pretty-print
#                 # ============================================================
#                 elif file_ext == 'json' or att.url.startswith('data:application/json'):
#                     try:
#                         decoded = _decode_data_uri(att.url)
                        
#                         if not decoded:
#                             raise ValueError("Failed to decode JSON data URI")
                        
#                         json_data = json.loads(decoded)
#                         pretty_json = json.dumps(json_data, indent=2)
                        
#                         json_preview = f"""JSON FILE: {att.name}
# {pretty_json[:5000]}
# """
#                         attachment_content.append({
#                             "type": "text",
#                             "text": json_preview
#                         })
#                         print(f"✓ Parsed JSON: {att.name}")
                    
#                     except json.JSONDecodeError as json_error:
#                         print(f"⚠️  JSON parse error for {att.name}: {json_error}")
#                         # Fallback: Treat as text
#                         try:
#                             decoded = _decode_data_uri(att.url)
#                             attachment_content.append({
#                                 "type": "text",
#                                 "text": f"TEXT FILE: {att.name} (invalid JSON)\n``````"
#                             })
#                         except:
#                             attachment_content.append({
#                                 "type": "text",
#                                 "text": f"JSON FILE: {att.name} - Failed to parse, use raw content in HTML"
#                             })
                    
#                     except Exception as e:
#                         print(f"⚠️  Error processing JSON {att.name}: {e}")
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"JSON FILE: {att.name} - Processing failed"
#                         })
                
#                 # ============================================================
#                 # PYTHON FILES: .py
#                 # ============================================================
#                 elif file_ext == 'py':
#                     try:
#                         decoded = _decode_data_uri(att.url)
                        
#                         if not decoded:
#                             raise ValueError("Failed to decode Python file")
                        
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"""PYTHON FILE: {att.name}
# {decoded[:5000]}
# """
#                         })
#                         print(f"✓ Added text file: {att.name}")
                    
#                     except Exception as txt_error:
#                         print(f"⚠️  Text file error for {att.name}: {txt_error}")
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"TEXT FILE: {att.name} - Failed to load"
#                         })
                
#                 # ============================================================
#                 # HTML/XML FILES: .html, .xml
#                 # ============================================================
#                 elif file_ext in ['html', 'xml']:
#                     try:
#                         decoded = _decode_data_uri(att.url)
                        
#                         if not decoded:
#                             raise ValueError(f"Failed to decode {file_ext.upper()} file")
                        
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"""{file_ext.upper()} FILE: {att.name}
# {decoded[:5000]}
# """
#                         })
#                         print(f"✓ Added {file_ext.upper()}: {att.name}")
                    
#                     except Exception as markup_error:
#                         print(f"⚠️  {file_ext.upper()} file error for {att.name}: {markup_error}")
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"{file_ext.upper()} FILE: {att.name} - Failed to load"
#                         })
                
#                 # ============================================================
#                 # YAML FILES: .yaml, .yml
#                 # ============================================================
#                 elif file_ext in ['yaml', 'yml']:
#                     try:
#                         decoded = _decode_data_uri(att.url)
                        
#                         if not decoded:
#                             raise ValueError("Failed to decode YAML file")
                        
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"""YAML FILE: {att.name}
# {decoded[:5000]}
# """
#                         })
#                         print(f"✓ Added YAML: {att.name}")
                    
#                     except Exception as yaml_error:
#                         print(f"⚠️  YAML file error for {att.name}: {yaml_error}")
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"YAML FILE: {att.name} - Failed to load"
#                         })
                
#                 # ============================================================
#                 # PDF FILES: Basic support (metadata only)
#                 # ============================================================
#                 elif file_ext == 'pdf' or att.url.startswith('data:application/pdf'):
#                     try:
#                         # Calculate file size for user info
#                         if ',' in att.url:
#                             data_part = att.url.split(',', 1)[1]
#                             pdf_bytes = base64.b64decode(data_part)
#                             size_kb = len(pdf_bytes) / 1024
                            
#                             attachment_content.append({
#                                 "type": "text",
#                                 "text": f"""PDF FILE: {att.name} ({size_kb:.1f} KB)
# Note: This is a PDF document. The application should:
# - Provide a download link for the PDF
# - Or use a PDF.js viewer for in-browser display
# - Include instructions for users to download and view
# """
#                             })
#                             print(f"✓ Noted PDF: {att.name} ({size_kb:.1f} KB)")
#                         else:
#                             raise ValueError("Invalid PDF data URI")
                    
#                     except Exception as pdf_error:
#                         print(f"⚠️  PDF processing error for {att.name}: {pdf_error}")
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"PDF FILE: {att.name} - Provide download functionality in HTML"
#                         })
                
#                 # ============================================================
#                 # PROJECT FILES: Dockerfile, requirements.txt, etc.
#                 # ============================================================
#                 elif att.name in ['Dockerfile', 'requirements.txt', 'pyproject.toml', '.env.example', 'package.json']:
#                     try:
#                         decoded = _decode_data_uri(att.url)
                        
#                         if not decoded:
#                             raise ValueError("Failed to decode project file")
                        
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"""PROJECT FILE: {att.name}
# {decoded[:5000]}
# """
#                         })
#                         print(f"✓ Added project file: {att.name}")
                    
#                     except Exception as proj_error:
#                         print(f"⚠️  Project file error for {att.name}: {proj_error}")
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"PROJECT FILE: {att.name} - Failed to load"
#                         })
                
#                 # ============================================================
#                 # JUPYTER NOTEBOOKS: .ipynb
#                 # ============================================================
#                 elif file_ext == 'ipynb':
#                     try:
#                         decoded = _decode_data_uri(att.url)
                        
#                         if not decoded:
#                             raise ValueError("Failed to decode notebook")
                        
#                         notebook = json.loads(decoded)
                        
#                         # Extract code cells
#                         code_cells = [
#                             cell['source'] for cell in notebook.get('cells', [])
#                             if cell.get('cell_type') == 'code' and cell.get('source')
#                         ]
                        
#                         if code_cells:
#                             code_preview = '\n\n'.join([''.join(cell) for cell in code_cells[:3]])
#                             attachment_content.append({
#                                 "type": "text",
#                                 "text": f"""JUPYTER NOTEBOOK: {att.name}
# Code cells preview (first 3):
# {code_preview[:5000]}
# """
#                             })
#                             print(f"✓ Parsed notebook: {att.name} ({len(code_cells)} code cells)")
#                         else:
#                             raise ValueError("No code cells found")
                    
#                     except json.JSONDecodeError as nb_error:
#                         print(f"⚠️  Notebook JSON parse error for {att.name}: {nb_error}")
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"NOTEBOOK FILE: {att.name} - Invalid notebook format"
#                         })
                    
#                     except Exception as nb_error:
#                         print(f"⚠️  Notebook processing error for {att.name}: {nb_error}")
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"NOTEBOOK FILE: {att.name} - Failed to parse code cells"
#                         })
                
#                 # ============================================================
#                 # FALLBACK: Unknown or generic files
#                 # ============================================================
#                 else:
#                     try:
#                         decoded = _decode_data_uri(att.url)
                        
#                         if decoded and len(decoded) < 10000:
#                             # Small file - try to include it
#                             attachment_content.append({
#                                 "type": "text",
#                                 "text": f"""FILE: {att.name} (type: {file_ext or 'unknown'})
# {decoded[:5000]}
# """
#                             })
#                             print(f"✓ Added generic file: {att.name}")
#                         else:
#                             # Large or binary file
#                             print(f"⚠️  Skipped large/binary file: {att.name} ({len(decoded) if decoded else 0} bytes)")
#                             attachment_content.append({
#                                 "type": "text",
#                                 "text": f"FILE: {att.name} - Large file, provide download link in HTML"
#                             })
                    
#                     except Exception as generic_error:
#                         print(f"⚠️  Generic file error for {att.name}: {generic_error}")
#                         attachment_content.append({
#                             "type": "text",
#                             "text": f"FILE: {att.name} - Failed to process"
#                         })
            
#             except Exception as outer_error:
#                 # Catch-all for any unexpected errors in attachment processing
#                 print(f"❌ CRITICAL: Unexpected error processing {att.name}: {outer_error}")
#                 import traceback
#                 traceback.print_exc()
#                 # Add minimal fallback entry
#                 attachment_content.append({
#                     "type": "text",
#                     "text": f"ATTACHMENT: {att.name} - Processing failed due to unexpected error"
#                 })
#                 # Continue with other attachments
#                 continue
        
#         attachments_summary = "\n".join(attachment_descriptions) if attachment_descriptions else "None"
        
#         # ====================================================================
#         # BUILD PROMPT
#         # ====================================================================
        
#         # Existing code section for Round 2
#         if is_round_two and existing_code:
#             code_preview = existing_code if len(existing_code) < 3000 else existing_code[:3000] + "\n... [truncated]"
#             existing_code_section = f"""


#         {'='*70}
#         CRITICAL: EXISTING CODE FROM ROUND 1 (PRESERVE ALL FEATURES)
#         {'='*70}


#         {code_preview}


#         MODIFICATION RULES:
#         - Keep ALL existing buttons, elements, and functionality
#         - ADD new features only
#         - Output must be equal or larger in features, never smaller
#         {'='*70}
#         """
#         else:
#             existing_code_section = ""
        
#         # Task instruction
#         if is_round_two:
#             task_instruction = f"""You are MODIFYING existing code.


#         BRIEF (new features to ADD): {brief}


#         The existing code is shown above. Your job: ADD the new features while keeping everything that already works intact.
#         🚨 CRITICAL PRESERVATION RULES:
#         1. Keep ALL existing data structures (CSV arrays, JSON objects)
#         2. Keep ALL existing elements (buttons, tables, charts)
#         3. Keep ALL existing functionality
#         4. ADD new features WITHOUT breaking old ones
#         5. If you see hardcoded data (e.g., salesData = [...]), PRESERVE IT EXACTLY
#         6. If attachments include data files, use them to SUPPLEMENT existing data, not replace it

#         ATTACHED FILES:
#         These files contain the ORIGINAL data from Round 1 that was embedded in the HTML.
#         Use them to ensure data integrity while adding new features.
#         """
#         else:
#             task_instruction = f"""You are CREATING new code from scratch.


#         BRIEF: {brief}
#         """
                
#         # Main prompt
#         prompt_text = f"""You are an expert full-stack web developer.

#         {task_instruction}

#         TASK ID: {task_id}

#         {existing_code_section}

#         REQUIREMENTS (must pass these checks):
#         {checks_info}

#         CRITICAL OUTPUT REQUIREMENTS:
#         You MUST format your response EXACTLY like this, with NO additional text before or after:

#         ATTACHMENTS PROVIDED:
#         {attachments_summary}


#         The full content of attachments is shown below in this conversation.


#         INSTRUCTIONS:
#         1. {"Modify the existing HTML above - preserve ALL features, add new ones" if is_round_two else "Generate complete index.html with inline CSS and JavaScript"}
#         2. Use Bootstrap 5.3+ from CDN (https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css)
#         3. {"Keep ALL existing DOM elements (buttons, inputs, etc.) and add new required elements" if is_round_two else "Implement all required DOM elements specified in checks"}
#         4. **CRITICAL - Process attachments correctly:**
#         - Images (.png, .jpg): Display in <img> tags using data URI from attachments
#         - CSV files: Parse data and use in application (e.g., display in table, use for visualization)
#         - JSON files: Parse and integrate data into application logic
#         - Text files: Display or utilize content as appropriate
#         5. Include proper error handling and loading states
#         6. Make UI professional, responsive, and accessible
#         7. Add clear comments explaining functionality


#         {"🚨 REMINDER: Do NOT rebuild from scratch. Take existing code, keep everything, and ADD new features on top." if is_round_two else ""}

    
#         OUTPUT FORMAT:
#         Provide exactly two files:
#         START YOUR RESPONSE IMMEDIATELY WITH: ### FILE: index.html


#         FILE: index.html
#         [Complete self-contained HTML with inline CSS and JavaScript]

#         FILE: README.md

#         Generate the {"enhanced" if is_round_two else "new"} code now:"""


#         # ====================================================================
#         # BUILD MESSAGES FOR GPT-4
#         # ====================================================================
        
#         system_prompt = (
#             "You are an expert web developer who PRESERVES existing code when modifying. "
#             "When given existing code, you MUST keep ALL features and only ADD new ones. "
#             "You can process images, CSV, JSON, text files, and code files from data URIs. "
#             "You generate production-ready, self-contained HTML applications."
#         ) if is_round_two else (
#             "You are an expert web developer who creates clean, production-ready, self-contained web applications. "
#             "You can process images, CSV, JSON, text files, and code files from data URIs."
#         )
        
#         messages = [
#             {
#                 "role": "system",
#                 "content": system_prompt
#             },
#             {
#                 "role": "user",
#                 "content": [
#                     {"type": "text", "text": prompt_text},
#                     *attachment_content  # All processed attachments (images + text files)
#                 ]
#             }
#         ]
        
#         # ====================================================================
#         # CALL GPT-4O (has vision + text capabilities)
#         # ====================================================================
        
#         print(f"📤 Sending to GPT-4o with {len(attachment_content)} attachments...")
        
#         response = client.chat.completions.create(
#             model="gpt-4o",  # gpt-4o handles both vision and text
#             messages=messages,
#             max_tokens=4000,
#             temperature=0.5 if is_round_two else 0.7,
#         )
        
#         generated_text = response.choices[0].message.content
#         print(f"✓ LLM generated {len(generated_text)} characters of code")
        
#         # Debug output
#         print("\n" + "="*60)
#         print("DEBUG: LLM OUTPUT (first 1000 chars)")
#         print("="*60)
#         print(generated_text[:1000])
#         print("="*60 + "\n")
        
#         # ====================================================================
#         # PARSE OUTPUT
#         # ====================================================================
        
#         files = _parse_llm_output(generated_text)
        
#         if "index.html" not in files or "README.md" not in files:
#             raise ValueError("LLM output missing required files (index.html or README.md)")
        
#         # Validation for Round 2
#         if is_round_two and existing_code:
#             new_html = base64.b64decode(files["index.html"]).decode('utf-8')
#             if len(new_html) < len(existing_code) * 0.8:
#                 print(f"⚠ WARNING: Round 2 code is {len(new_html)} chars vs original {len(existing_code)} chars")
#                 print("⚠ This suggests features may have been removed!")
        
#         return files
            
#     except Exception as e:
#         print(f"CRITICAL ERROR in LLM code generation: {e}")
#         import traceback
#         traceback.print_exc()
#         raise
        
import re
import base64
from typing import Dict

def _parse_llm_output(generated_text: str) -> Dict[str, str]:
    """Parse LLM output to extract file contents, with multi-strategy parsing and strong validation."""
    files = {}

    def _encode_safe(filename: str, content: str) -> str:
        """Helper: safely encode content, validate, and log warnings."""
        if not content.strip():
            print(f"⚠️  Empty content for {filename}, skipping")
            return None
        if len(content) < 50:
            print(f"⚠️  Suspiciously short content for {filename}: {len(content)} chars")

        try:
            b64 = base64.b64encode(content.encode("utf-8")).decode("utf-8")
            base64.b64decode(b64)  # validation
            print(f"✓ Encoded {filename} ({len(content)} chars)")
            return b64
        except Exception as e:
            print(f"❌ Failed to encode {filename}: {e}")
            return None

    # Strategy 1: Code blocks
    code_pattern = r"```(\w+)\s*\n(.*?)\n```"
    matches = re.findall(code_pattern, generated_text, re.DOTALL | re.IGNORECASE)
    for lang, content in matches:
        lang_lower = lang.lower()
        if lang_lower == "html":
            encoded = _encode_safe("index.html", content.strip())
            if encoded: files["index.html"] = encoded
        elif lang_lower in ["markdown", "md"]:
            encoded = _encode_safe("README.md", content.strip())
            if encoded: files["README.md"] = encoded

    # Strategy 2: Raw HTML detection
    if "index.html" not in files:
        html_match = re.search(r"<!DOCTYPE html>.*?</html>", generated_text, re.DOTALL | re.IGNORECASE)
        if html_match:
            html_content = html_match.group(0)
            encoded = _encode_safe("index.html", html_content)
            if encoded: files["index.html"] = encoded

    # Strategy 3: Markdown headings
    if "README.md" not in files:
        readme_lines = [line for line in generated_text.split("\n") if line.strip().startswith("#")]
        if readme_lines:
            first_heading_pos = generated_text.find(readme_lines[0])
            readme_content = generated_text[first_heading_pos:].strip()
            if "</html>" in readme_content:
                readme_content = readme_content.split("</html>")[-1].strip()
            encoded = _encode_safe("README.md", readme_content)
            if encoded: files["README.md"] = encoded

    # Strategy 4: FILE markers
    if "index.html" not in files or "README.md" not in files:
        parts = re.split(r"FILE:\s*(index\.html|README\.md)", generated_text, flags=re.IGNORECASE)
        for i in range(1, len(parts), 2):
            if i + 1 >= len(parts): break
            filename = parts[i].strip()
            content = re.sub(r"```[\w-]*\n|```", "", parts[i + 1]).strip()
            encoded = _encode_safe(filename, content)
            if encoded: files[filename] = encoded

    # Fallback
    if not files:
        print("⚠️  No valid files extracted. Returning placeholder content.")
        fallback_html = "<html><body><h1>LLM output incomplete</h1></body></html>"
        fallback_md = "# Incomplete Output\nNo content extracted."
        files["index.html"] = base64.b64encode(fallback_html.encode()).decode()
        files["README.md"] = base64.b64encode(fallback_md.encode()).decode()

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

# Add this near the top with other helper functions (around line 180)

def _decode_data_uri(data_uri: str) -> str:
    """
    Decode a data URI to text.
    Handles: data:text/csv;base64,ABC123 or data:application/json;base64,XYZ789
    
    Returns decoded string content.
    """
    try:
        if ',' not in data_uri:
            return data_uri
        
        # Split metadata from data
        header, data = data_uri.split(',', 1)
        
        # Check encoding
        if 'base64' in header:
            decoded_bytes = base64.b64decode(data)
            # Try UTF-8, fall back to latin-1 for special characters
            try:
                return decoded_bytes.decode('utf-8')
            except UnicodeDecodeError:
                return decoded_bytes.decode('latin-1', errors='ignore')
        else:
            # URL-encoded plain text
            import urllib.parse
            return urllib.parse.unquote(data)
    
    except Exception as e:
        print(f"⚠ Data URI decode error: {e}")
        return ""

def _extract_embedded_data_from_html(html_content: str) -> List[Attachment]:
    """
    Extract data that was embedded in Round 1 HTML and reconstruct as attachments.
    This allows GPT to access original data in Round 2 even if not provided.
    
    Supports: CSV, JSON, Images, Python, Markdown, YAML, HTML/XML, PDF, 
              Project files, Jupyter notebooks, and generic text files.
    
    Returns: List of reconstructed Attachment objects
    """
    import re
    import html as html_module
    reconstructed_attachments = []
    
    print("\n" + "="*60)
    print("EXTRACTING EMBEDDED DATA FROM ROUND 1 HTML")
    print("="*60)
    
    try:
        # ================================================================
        # 1. EXTRACT CSV DATA from JavaScript arrays
        # ================================================================
        # Improved patterns to catch more variations
        csv_patterns = [
            # Pattern 1: const variableData = [['Header'], ['Row']];
            (r'const\s+(\w+Data)\s*=\s*\[(.*?)\];', 'Data'),
            # Pattern 2: const variable = [['Header'], ['Row']];  (no Data suffix)
            (r'const\s+(\w+)\s*=\s*\[\s*\[.*?\]\s*,\s*\[.*?\]\s*(?:,\s*\[.*?\]\s*)*\];', 'General'),
            # Pattern 3: var/let arrays
            (r'(?:var|let)\s+(\w+)\s*=\s*\[\s*\[.*?\]\s*,\s*\[.*?\]\s*(?:,\s*\[.*?\]\s*)*\];', 'VarLet'),
        ]

        for csv_pattern, pattern_type in csv_patterns:
            csv_matches = re.findall(csv_pattern, html_content, re.DOTALL)
            
            for match in csv_matches:
                if pattern_type == 'Data':
                    var_name, array_content = match
                else:
                    var_name = match
                    # Extract array content manually
                    full_match = re.search(rf'const\s+{var_name}\s*=\s*(\[.*?\]);', html_content, re.DOTALL)
                    if not full_match:
                        continue
                    array_content = full_match.group(1)
                
                try:
                    # Skip if already processed or if it's JSON-like
                    if any(att.name.startswith(var_name.lower()) for att in reconstructed_attachments):
                        continue
                    
                    # Validate it's CSV-like (has nested arrays with commas)
                    if array_content.count('[') >= 2 and array_content.count(',') >= 2:
                        rows = []
                        
                        # Parse nested arrays
                        for line in array_content.split('],'):
                            cleaned = line.strip().replace('[', '').replace(']', '').replace("'", '').replace('"', '')
                            if cleaned:
                                rows.append(cleaned)
                        
                        if len(rows) >= 2:  # At least header + 1 data row
                            csv_content = '\n'.join(rows)
                            csv_b64 = base64.b64encode(csv_content.encode()).decode()
                            
                            reconstructed_attachments.append(Attachment(
                                name=f"{var_name.replace('Data', '').lower()}_data.csv",
                                url=f"data:text/csv;base64,{csv_b64}"
                            ))
                            print(f"✓ Reconstructed CSV: {var_name} ({len(rows)} rows)")
                except Exception as e:
                    print(f"⚠️  Failed to extract CSV from {var_name}: {e}")
        
        # ================================================================
        # 2. EXTRACT JSON DATA from JavaScript objects/arrays
        # ================================================================
        # Pattern: const products = [{id: 1, name: "X"}, ...];
        json_pattern = r'const\s+(\w+)\s*=\s*(\[[\s\S]*?\]);'
        json_matches = re.findall(json_pattern, html_content, re.DOTALL)
        
        for var_name, json_str in json_matches:
            try:
                # Skip if already captured as CSV
                if var_name.endswith('Data'):
                    continue
                
                # Try to parse as JSON
                data = json.loads(json_str)
                
                # Wrap in object if it's an array
                if isinstance(data, list):
                    data = {var_name: data}
                
                json_content = json.dumps(data, indent=2)
                json_b64 = base64.b64encode(json_content.encode()).decode()
                
                reconstructed_attachments.append(Attachment(
                    name=f"{var_name.lower()}.json",
                    url=f"data:application/json;base64,{json_b64}"
                ))
                print(f"✓ Reconstructed JSON: {var_name}.json")
            except Exception as e:
                print(f"⚠️  Failed to extract JSON from {var_name}: {e}")
        
        # ================================================================
        # 3. EXTRACT IMAGES from img src data URIs
        # ================================================================
        # Pattern: <img src="data:image/png;base64,..." alt="logo.png">
        img_pattern = r'<img[^>]+src="(data:image/[^"]+)"[^>]*(?:alt="([^"]*)")?'
        img_matches = re.findall(img_pattern, html_content)
        
        for data_uri, alt_text in img_matches:
            try:
                # Determine filename from alt text or use generic
                name = alt_text.strip() if alt_text.strip() else "embedded_image.png"
                
                # Ensure proper extension
                if not any(name.endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.gif', '.webp']):
                    # Detect format from data URI
                    if 'image/png' in data_uri:
                        name = name.replace('.', '_') + '.png'
                    elif 'image/jpeg' in data_uri or 'image/jpg' in data_uri:
                        name = name.replace('.', '_') + '.jpg'
                    else:
                        name = name.replace('.', '_') + '.png'
                
                reconstructed_attachments.append(Attachment(
                    name=name,
                    url=data_uri
                ))
                print(f"✓ Reconstructed image: {name}")
            except Exception as e:
                print(f"⚠️  Failed to extract image: {e}")
        
        # ================================================================
        # 4. EXTRACT PYTHON CODE from <pre><code> blocks
        # ================================================================
        # Pattern: <pre><code class="language-python">import pandas...</code></pre>
        python_pattern = r'<pre><code[^>]*(?:class="[^"]*python[^"]*")?>(.*?)</code></pre>'
        python_matches = re.findall(python_pattern, html_content, re.DOTALL | re.IGNORECASE)
        
        python_idx = 1
        for code_content in python_matches:
            try:
                # Unescape HTML entities
                code_content = html_module.unescape(code_content).strip()
                
                # Check if it's Python code
                if len(code_content) > 50 and any(keyword in code_content for keyword in ['import ', 'def ', 'class ', 'pandas', 'numpy']):
                    code_b64 = base64.b64encode(code_content.encode()).decode()
                    
                    reconstructed_attachments.append(Attachment(
                        name=f"data_processor_{python_idx}.py",
                        url=f"data:text/plain;base64,{code_b64}"
                    ))
                    print(f"✓ Reconstructed Python: data_processor_{python_idx}.py")
                    python_idx += 1
            except Exception as e:
                print(f"⚠️  Failed to extract Python code: {e}")
        
        # ================================================================
        # 5. EXTRACT MARKDOWN from multiple sources
        # ================================================================
        markdown_sources = []

        # Source 1: Divs/sections with markdown-related classes
        pattern1 = r'<(?:div|section)[^>]*class="[^"]*(?:markdown|instructions|docs|content)[^"]*"[^>]*>(.*?)</(?:div|section)>'
        markdown_sources.extend(re.findall(pattern1, html_content, re.DOTALL | re.IGNORECASE))

        # Source 2: Divs/sections with markdown-related IDs
        pattern2 = r'<(?:div|section)[^>]*id="[^"]*(?:markdown|instructions|docs|readme)[^"]*"[^>]*>(.*?)</(?:div|section)>'
        markdown_sources.extend(re.findall(pattern2, html_content, re.DOTALL | re.IGNORECASE))

        # Source 3: Pre tags with markdown
        pattern3 = r'<pre[^>]*class="[^"]*markdown[^"]*"[^>]*>(.*?)</pre>'
        markdown_sources.extend(re.findall(pattern3, html_content, re.DOTALL | re.IGNORECASE))

        # Source 4: Content between ## headers (markdown structure)
        pattern4 = r'(##\s+.+?(?=##|$))'
        markdown_sources.extend(re.findall(pattern4, html_content, re.DOTALL))

        md_idx = 1
        for md_content in markdown_sources:
            try:
                # Remove HTML tags and unescape
                md_text = re.sub(r'<[^>]+>', '', md_content)
                md_text = html_module.unescape(md_text).strip()
                
                # Validate it looks like markdown (has headers, lists, or bold)
                markdown_indicators = ['##', '**', '- ', '* ', '1. ', '> ']
                if len(md_text) > 100 and any(indicator in md_text for indicator in markdown_indicators):
                    # Skip if already extracted
                    if any(md_text[:50] in str(att.url) for att in reconstructed_attachments):
                        continue
                    
                    md_b64 = base64.b64encode(md_text.encode()).decode()
                    
                    reconstructed_attachments.append(Attachment(
                        name=f"instructions_{md_idx}.md",
                        url=f"data:text/plain;base64,{md_b64}"
                    ))
                    print(f"✓ Reconstructed Markdown: instructions_{md_idx}.md ({len(md_text)} chars)")
                    md_idx += 1
            except Exception as e:
                print(f"⚠️  Failed to extract Markdown: {e}")

                
        # ================================================================
        # 6. EXTRACT YAML from <pre><code> with YAML content
        # ================================================================
        yaml_pattern = r'<pre><code[^>]*(?:class="[^"]*yaml[^"]*")?>(.*?)</code></pre>'
        yaml_matches = re.findall(yaml_pattern, html_content, re.DOTALL | re.IGNORECASE)
        
        yaml_idx = 1
        for yaml_content in yaml_matches:
            try:
                yaml_text = html_module.unescape(yaml_content).strip()
                
                # Check if it's YAML (has colons and indentation)
                if len(yaml_text) > 50 and ':' in yaml_text and ('  ' in yaml_text or '\n' in yaml_text):
                    # Additional validation: not Python, not JSON
                    if 'import ' not in yaml_text and not yaml_text.startswith('{'):
                        yaml_b64 = base64.b64encode(yaml_text.encode()).decode()
                        
                        reconstructed_attachments.append(Attachment(
                            name=f"config_{yaml_idx}.yaml",
                            url=f"data:text/plain;base64,{yaml_b64}"
                        ))
                        print(f"✓ Reconstructed YAML: config_{yaml_idx}.yaml")
                        yaml_idx += 1
            except Exception as e:
                print(f"⚠️  Failed to extract YAML: {e}")
        
        # ================================================================
        # 7. EXTRACT HTML/XML snippets embedded in <pre> or <textarea>
        # ================================================================
        html_snippet_pattern = r'<(?:pre|textarea)[^>]*>((?:<!DOCTYPE|<html|<\?xml).*?)</(?:pre|textarea)>'
        html_matches = re.findall(html_snippet_pattern, html_content, re.DOTALL | re.IGNORECASE)
        
        html_idx = 1
        for html_snippet in html_matches:
            try:
                snippet = html_module.unescape(html_snippet).strip()
                
                if len(snippet) > 100:
                    snippet_b64 = base64.b64encode(snippet.encode()).decode()
                    
                    # Detect if XML or HTML
                    ext = 'xml' if '<?xml' in snippet else 'html'
                    
                    reconstructed_attachments.append(Attachment(
                        name=f"snippet_{html_idx}.{ext}",
                        url=f"data:text/{ext};base64,{snippet_b64}"
                    ))
                    print(f"✓ Reconstructed {ext.upper()}: snippet_{html_idx}.{ext}")
                    html_idx += 1
            except Exception as e:
                print(f"⚠️  Failed to extract HTML/XML: {e}")
        
        # ================================================================
        # 8. EXTRACT PDF REFERENCES (download links)
        # ================================================================
        # Look for download links or embedded PDF references
        pdf_pattern = r'<a[^>]+href="(data:application/pdf[^"]+)"[^>]*>([^<]*)</a>'
        pdf_matches = re.findall(pdf_pattern, html_content)
        
        for data_uri, link_text in pdf_matches:
            try:
                name = link_text.strip() if link_text.strip() else "document.pdf"
                if not name.endswith('.pdf'):
                    name += '.pdf'
                
                reconstructed_attachments.append(Attachment(
                    name=name,
                    url=data_uri
                ))
                print(f"✓ Reconstructed PDF: {name}")
            except Exception as e:
                print(f"⚠️  Failed to extract PDF: {e}")
        
        # ================================================================
        # 9. EXTRACT PROJECT FILES (requirements.txt, Dockerfile, etc.)
        # ================================================================
        # Look for specific project file patterns in <pre> blocks
        project_file_patterns = {
            'requirements.txt': r'<pre[^>]*id="requirements"[^>]*>(.*?)</pre>',
            'Dockerfile': r'<pre[^>]*id="dockerfile"[^>]*>(.*?)</pre>',
            'pyproject.toml': r'<pre[^>]*id="pyproject"[^>]*>(.*?)</pre>',
            'package.json': r'<pre[^>]*id="package"[^>]*>(.*?)</pre>',
        }
        
        for filename, pattern in project_file_patterns.items():
            matches = re.findall(pattern, html_content, re.DOTALL | re.IGNORECASE)
            if matches:
                try:
                    content = html_module.unescape(matches[0]).strip()
                    if len(content) > 20:
                        content_b64 = base64.b64encode(content.encode()).decode()
                        
                        reconstructed_attachments.append(Attachment(
                            name=filename,
                            url=f"data:text/plain;base64,{content_b64}"
                        ))
                        print(f"✓ Reconstructed project file: {filename}")
                except Exception as e:
                    print(f"⚠️  Failed to extract {filename}: {e}")
        
        # ================================================================
        # 10. EXTRACT JUPYTER NOTEBOOK CELLS
        # ================================================================
        # Look for notebook-style code cells (usually have cell markers)
        notebook_pattern = r'<div[^>]+class="[^"]*(?:cell|jupyter)[^"]*"[^>]*>.*?<code[^>]*>(.*?)</code>.*?</div>'
        notebook_matches = re.findall(notebook_pattern, html_content, re.DOTALL | re.IGNORECASE)
        
        if len(notebook_matches) >= 2:  # At least 2 cells to consider it a notebook
            try:
                # Reconstruct notebook structure
                cells = []
                for cell_content in notebook_matches:
                    code = html_module.unescape(cell_content).strip()
                    cells.append({
                        "cell_type": "code",
                        "source": code.split('\n'),
                        "metadata": {},
                        "outputs": []
                    })
                
                notebook = {
                    "cells": cells,
                    "metadata": {},
                    "nbformat": 4,
                    "nbformat_minor": 2
                }
                
                nb_content = json.dumps(notebook, indent=2)
                nb_b64 = base64.b64encode(nb_content.encode()).decode()
                
                reconstructed_attachments.append(Attachment(
                    name="reconstructed_notebook.ipynb",
                    url=f"data:application/json;base64,{nb_b64}"
                ))
                print(f"✓ Reconstructed Jupyter Notebook ({len(cells)} cells)")
            except Exception as e:
                print(f"⚠️  Failed to reconstruct notebook: {e}")
        
        # ================================================================
        # 11. EXTRACT GENERIC TEXT FILES from labeled sections
        # ================================================================
        # Look for divs/sections with file-related classes or ids
        generic_pattern = r'<(?:div|section|pre)[^>]*(?:id|class)="[^"]*(?:file|content|data)[^"]*"[^>]*>(.*?)</(?:div|section|pre)>'
        generic_matches = re.findall(generic_pattern, html_content, re.DOTALL | re.IGNORECASE)
        
        generic_idx = 1
        for content in generic_matches:
            try:
                text = re.sub(r'<[^>]+>', '', content)
                text = html_module.unescape(text).strip()
                
                # Only process if substantial and not already captured
                if len(text) > 100 and not any(text in str(att.url) for att in reconstructed_attachments):
                    text_b64 = base64.b64encode(text.encode()).decode()
                    
                    reconstructed_attachments.append(Attachment(
                        name=f"extracted_text_{generic_idx}.txt",
                        url=f"data:text/plain;base64,{text_b64}"
                    ))
                    print(f"✓ Reconstructed text file: extracted_text_{generic_idx}.txt")
                    generic_idx += 1
            except Exception as e:
                print(f"⚠️  Failed to extract generic text: {e}")
        
        # ================================================================
        # SUMMARY
        # ================================================================
        print("="*60)
        print(f"✓ EXTRACTION COMPLETE: {len(reconstructed_attachments)} files reconstructed")
        
        if reconstructed_attachments:
            print("\nReconstructed files:")
            for att in reconstructed_attachments:
                print(f"  - {att.name}")
        else:
            print("⚠️  No data could be extracted from Round 1 HTML")
        
        print("="*60 + "\n")
        
        return reconstructed_attachments
    
    except Exception as e:
        print(f"❌ CRITICAL ERROR during data extraction: {e}")
        import traceback
        traceback.print_exc()
        return []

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
    """Background task to process Round 1 with robust error handling."""
    start_time = datetime.now()
    print(f"\n{'='*60}")
    print(f"PROCESSING ROUND 1: {data.task}")
    print(f"{'='*60}")
    
    try:
        repo_url = f"https://github.com/{owner}/{repo_name}"
        pages_url = f"https://{owner}.github.io/{repo_name}/"
        
        # Step 1: Create repository (or verify it exists)
        print("\n[1/6] Creating GitHub repository...")
        try:
            _create_repo(repo_name, token)
            print(f"✓ Repository '{repo_name}' created successfully")
        except Exception as repo_error:
            if "already exists" in str(repo_error).lower():
                print(f"✓ Repository '{repo_name}' already exists, continuing...")
            else:
                raise
        
        # Step 2: Enable GitHub Pages
        print("\n[2/6] Enabling GitHub Pages...")
        try:
            _enable_pages(owner, repo_name, token)
            print(f"✓ GitHub Pages enabled for '{repo_name}'")
        except Exception as pages_error:
            if "already enabled" in str(pages_error).lower() or "409" in str(pages_error):
                print(f"✓ GitHub Pages already enabled for '{repo_name}'")
            else:
                raise
        
        # Step 3: Generate code with LLM
        print("\n[3/6] Generating code with LLM...")
        
        try:
            files_to_push = _llm_generate_code_hybrid(  # CHANGED
                task_id=data.task,                          # CHANGED: added task_id=
                brief=data.brief,
                checks=data.checks,
                attachments=data.attachments,
                is_round_two=False,
                existing_code=None                          # ADDED
            )

            
            # Validate files were generated
            if not files_to_push:
                raise ValueError("LLM generated no files")
            
            if "index.html" not in files_to_push:
                raise ValueError("LLM did not generate index.html")
            
            if "README.md" not in files_to_push:
                raise ValueError("LLM did not generate README.md")
            
        except Exception as llm_error:
            print(f"❌ LLM generation failed: {llm_error}")
            print("Using fallback placeholder code...")
            files_to_push = _generate_placeholder_code(data.task, data.brief, False)
        
        # Step 4: Push files with SHA handling for existing files
        print("\n[4/6] Pushing files to repository...")
        latest_commit_sha = ""
        push_errors = []
        
        for path, content_b64 in files_to_push.items():
            try:
                # CRITICAL FIX: Get existing file SHA if it exists
                existing_sha = _get_file_sha(owner, repo_name, path, token)
                
                if existing_sha:
                    print(f"  File {path} exists (SHA: {existing_sha[:7]}), updating...")
                    commit_msg = f"R1: Update {path} for task {data.task}"
                else:
                    print(f"  Creating new file {path}...")
                    commit_msg = f"R1: Add {path} for task {data.task}"
                
                # Push with appropriate SHA
                sha = _push_file_content(
                    owner, repo_name, path, content_b64, commit_msg, token, sha=existing_sha
                )
                
                if sha:
                    latest_commit_sha = sha
                    
            except Exception as push_error:
                error_msg = f"Failed to push {path}: {push_error}"
                print(f"❌ {error_msg}")
                push_errors.append(error_msg)
                continue
        
        # Check if at least one file was pushed
        if push_errors and not latest_commit_sha:
            raise Exception(f"All file pushes failed: {'; '.join(push_errors)}")
        
        if push_errors:
            print(f"⚠️  Warning: {len(push_errors)} file(s) failed to push")
        
        # Step 5: Wait for deployment
        print("\n[5/6] Waiting for GitHub Pages deployment...")
        time.sleep(15)
        
        # Step 6: Send evaluation ping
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
        print(f"Files pushed: {len(files_to_push) - len(push_errors)}/{len(files_to_push)}")
        if push_errors:
            print(f"Failed files: {', '.join([e.split(':')[0] for e in push_errors])}")
        print(f"Evaluation Ping: {'SUCCESS' if success else 'FAILED'}")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"❌ CRITICAL ERROR in Round 1 processing: {e}")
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
        try:
            headers = _get_github_headers(token)
            repo_check = requests.get(
                f"{GITHUB_API_BASE}/repos/{owner}/{repo_name}",
                headers=headers,
                timeout=10
            )
            repo_check.raise_for_status()
            print(f"✓ Repository '{repo_name}' verified")
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                raise ValueError(
                    f"Repository '{repo_name}' does not exist! "
                    f"You must run Round 1 first to create the repository."
                )
            raise
        # Step 1: Fetch existing code
        print("\n[1/6] Fetching existing Round 1 code...")
        existing_html = _get_existing_code(owner, repo_name, token)
        
        if not existing_html:
            print("⚠️  WARNING: No existing index.html found!")
            print("⚠️  This likely means Round 1 failed to push files.")
            print("⚠️  Generating Round 2 from scratch...")
        
        reconstructed_attachments = []
        
        if existing_html:
            reconstructed_attachments = _extract_embedded_data_from_html(existing_html)
        
        # ✅ NEW: Merge Round 1 data with Round 2 attachments
        combined_attachments = reconstructed_attachments + data.attachments
        
        if combined_attachments:
            print(f"✓ Total attachments for Round 2: {len(combined_attachments)}")
            print(f"  - Reconstructed from R1: {len(reconstructed_attachments)}")
            print(f"  - New from R2 request: {len(data.attachments)}")
        else:
            print("⚠️  No attachments available for Round 2")
        
        # Step 2: Generate modifications
        print("\n[2/6] Generating Round 2 modifications with LLM...")
        
        try:
            files_to_add = _llm_generate_code_hybrid(  # CHANGED
                task_id=data.task,                          # CHANGED: added task_id=
                brief=data.brief,
                checks=data.checks,
                attachments=combined_attachments,           # CHANGED: explicit parameter name
                is_round_two=True,
                existing_code=existing_html
            )

            if not files_to_add:
                raise ValueError("LLM generated no files")
            
            if "index.html" not in files_to_add:
                raise ValueError("LLM did not generate index.html")
        except Exception as llm_error:
            print(f"❌ LLM generation failed: {llm_error}")
            print("Using fallback placeholder code...")
            files_to_add = _generate_placeholder_code(data.task, data.brief, True)
        
        # Step 3: Prepare files for Round 2
        print("\n[3/6] Preparing files (keeping both Round 1 and Round 2)...")
        
        files_round2 = {}
        for filename, content_b64 in files_to_add.items():
            if filename == "index.html":
                # Create index-r2.html for Round 2
                files_round2["index-r2.html"] = content_b64
                print("✓ Created index-r2.html for Round 2")
                
                # ALSO create index.html if it doesn't exist (Round 1 recovery)
                if not existing_html:
                    files_round2["index.html"] = content_b64
                    print("✓ Created index.html (Round 1 recovery)")
                    
            elif filename == "README.md":
                # Update README
                readme_content = base64.b64decode(content_b64).decode('utf-8')
                enhanced_readme = f"""# TDS Project: {data.task}

## Round 1 and Round 2 Deployment

This repository contains implementations for both rounds:

- **Round 1**: [index.html](./index.html) - {'Original implementation' if existing_html else 'Recovered from Round 2'}
- **Round 2**: [index-r2.html](./index-r2.html) - Enhanced with additional features

## Live Demos

- [Round 1 Demo]({pages_url})
- [Round 2 Demo]({pages_url}index-r2.html)

{'> **Note**: Round 1 was recovered after initial failure.' if not existing_html else ''}

---

{readme_content}
"""
                files_round2["README.md"] = base64.b64encode(enhanced_readme.encode('utf-8')).decode('utf-8')
                print("✓ Updated README.md to document both rounds")
        
        # Step 4: Push files
        print("\n[4/6] Pushing Round 2 files to repository...")
        latest_commit_sha = ""
        
        for path, content_b64 in files_round2.items():
            sha = _get_file_sha(owner, repo_name, path, token)
            commit_msg = f"R2: {'Add' if not sha else 'Update'} {path} for task {data.task}"
            latest_commit_sha = _push_file_content(owner, repo_name, path, content_b64, commit_msg, token, sha)
        
        # Step 5: Wait for redeployment
        print("\n[5/6] Waiting for GitHub Pages redeployment...")
        time.sleep(15)
        
        # Step 6: Send evaluation ping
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
        print(f"ROUND 2 COMPLETE in {elapsed:.1f}s")
        print(f"Repository: {repo_url}")
        print(f"Round 1 URL: {pages_url}")
        print(f"Round 2 URL: {pages_url}index-r2.html")
        print(f"Evaluation Ping: {'SUCCESS' if success else 'FAILED'}")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"❌ ERROR in Round 2 processing: {e}")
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
