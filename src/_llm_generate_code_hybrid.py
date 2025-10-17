"""
Enterprise-Grade LLM Prompt Generation System (Hybrid Edition)
Combines superior prompting from enterprise system with robust attachment processing from legacy system.
Handles arbitrary JavaScript frameworks, complex requirements, and unpredictable grading scenarios.
Compatible with GPT-4o, Claude 3.5 Sonnet, and other advanced models.
"""

import os
import base64
import json
import re
import csv
import io
from typing import Dict, List, Optional, Tuple, Any
from urllib.parse import unquote

def _llm_generate_code_hybrid(
    task_id: str, 
    brief: str, 
    checks: List[str],
    attachments: List[Any],
    is_round_two: bool = False,
    existing_code: Optional[str] = None
) -> Dict[str, str]:
    """
    Hybrid enterprise-grade LLM code generation.
    Combines robust attachment processing with intelligent prompt engineering.
    """
    
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not configured")
    
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        # ====================================================================
        # SUPERIOR ATTACHMENT PROCESSING (From Legacy System)
        # ====================================================================
        attachment_content = []
        attachments_list = []
        
        for att in attachments:
            file_ext = att.name.split('.')[-1].lower() if '.' in att.name else ''
            attachments_list.append({"name": att.name, "url": att.url})
            
            try:
                # IMAGE FILES
                if att.url.startswith('data:image/'):
                    try:
                        if ',' not in att.url:
                            raise ValueError("Invalid data URI format")
                        
                        header, data_part = att.url.split(',', 1)
                        img_bytes = base64.b64decode(data_part)
                        
                        if len(img_bytes) < 100:
                            print(f"⚠️  Skipped tiny image: {att.name} ({len(img_bytes)} bytes)")
                            attachment_content.append({
                                "type": "text",
                                "text": f"IMAGE: {att.name} - Display using <img src=\"{att.url}\" alt=\"{att.name}\">"
                            })
                            continue
                        
                        # Enhanced image validation with OCR-specific checks
                        try:
                            from PIL import Image
                            import io
                            img = Image.open(io.BytesIO(img_bytes))
                            
                            # OCR-specific validation
                            if any(word in brief.lower() for word in ['ocr', 'tesseract', 'text extraction', 'captcha']):
                                if img.width < 50 or img.height < 20:
                                    print(f"⚠️  Image too small for OCR: {att.name} ({img.width}x{img.height})")
                                    attachment_content.append({
                                        "type": "text", 
                                        "text": f"OCR IMAGE: {att.name} ({img.width}x{img.height}px) - Too small for reliable text extraction"
                                    })
                                else:
                                    attachment_content.append({
                                        "type": "image_url",
                                        "image_url": {"url": att.url, "detail": "high"}
                                    })
                                    print(f"✓ Added OCR image: {att.name} ({img.width}x{img.height})")
                            else:
                                # Regular image processing
                                if img.width < 20 or img.height < 20:
                                    print(f"⚠️  Image too small: {att.name} ({img.width}x{img.height})")
                                    attachment_content.append({
                                        "type": "text",
                                        "text": f"IMAGE: {att.name} ({img.width}x{img.height}px) - Display in HTML with <img src=\"{att.url}\">"
                                    })
                                else:
                                    attachment_content.append({
                                        "type": "image_url",
                                        "image_url": {"url": att.url, "detail": "high"}
                                    })
                                    print(f"✓ Added image: {att.name} ({img.width}x{img.height})")
                                    
                        except ImportError:
                            # PIL not available
                            attachment_content.append({
                                "type": "image_url", 
                                "image_url": {"url": att.url, "detail": "high"}
                            })
                            print(f"✓ Added image (unchecked): {att.name}")
                            
                    except Exception as img_error:
                        print(f"⚠️  Image processing error for {att.name}: {img_error}")
                        attachment_content.append({
                            "type": "text",
                            "text": f"IMAGE FILE: {att.name} - Display in HTML using <img src=\"{att.url}\">"
                        })
                
                # CSV FILES
                elif file_ext == 'csv' or att.url.startswith('data:text/csv'):
                    try:
                        decoded = _decode_data_uri_hybrid(att.url)
                        
                        if not decoded:
                            raise ValueError("Failed to decode CSV data URI")
                        
                        csv_reader = csv.reader(io.StringIO(decoded))
                        rows = list(csv_reader)
                        
                        if not rows:
                            raise ValueError("CSV file is empty")
                        
                        headers = rows[0] if rows else []
                        sample_rows = rows[1:6] if len(rows) > 1 else []
                        
                        csv_preview = f"""CSV FILE: {att.name}

Headers: {', '.join(headers)}
Rows: {len(rows) - 1 if len(rows) > 0 else 0}

Sample data (first 5 rows):
{chr(10).join([','.join(row) for row in sample_rows])}

Full CSV data (first 5000 chars):
{decoded[:5000]}
"""
                        attachment_content.append({
                            "type": "text",
                            "text": csv_preview
                        })
                        print(f"✓ Parsed CSV: {att.name} ({len(rows)} rows)")
                        
                    except Exception as csv_error:
                        print(f"⚠️  CSV parsing error for {att.name}: {csv_error}")
                        try:
                            decoded = _decode_data_uri_hybrid(att.url)
                            attachment_content.append({
                                "type": "text",
                                "text": f"CSV FILE: {att.name} (raw content)\n{decoded[:5000] if decoded else 'Failed to decode'}"
                            })
                        except:
                            attachment_content.append({
                                "type": "text",
                                "text": f"CSV FILE: {att.name} - Failed to process, display as table in HTML"
                            })
                
                # JSON FILES  
                elif file_ext == 'json' or att.url.startswith('data:application/json'):
                    try:
                        decoded = _decode_data_uri_hybrid(att.url)
                        
                        if not decoded:
                            raise ValueError("Failed to decode JSON data URI")
                        
                        json_data = json.loads(decoded)
                        pretty_json = json.dumps(json_data, indent=2)
                        
                        json_preview = f"""JSON FILE: {att.name}
{pretty_json[:5000]}
"""
                        attachment_content.append({
                            "type": "text",
                            "text": json_preview
                        })
                        print(f"✓ Parsed JSON: {att.name}")
                        
                    except json.JSONDecodeError as json_error:
                        print(f"⚠️  JSON parse error for {att.name}: {json_error}")
                        try:
                            decoded = _decode_data_uri_hybrid(att.url)
                            attachment_content.append({
                                "type": "text", 
                                "text": f"TEXT FILE: {att.name} (invalid JSON)\n{decoded[:5000] if decoded else 'Failed to decode'}"
                            })
                        except:
                            attachment_content.append({
                                "type": "text",
                                "text": f"JSON FILE: {att.name} - Failed to parse, use raw content in HTML"
                            })
                    except Exception as e:
                        print(f"⚠️  Error processing JSON {att.name}: {e}")
                        attachment_content.append({
                            "type": "text",
                            "text": f"JSON FILE: {att.name} - Processing failed"
                        })
                
                # OTHER FILE TYPES (Python, HTML, XML, YAML, PDF, Notebooks, etc.)
                else:
                    processed = _process_generic_file_hybrid(att.name, att.url, file_ext)
                    if processed:
                        attachment_content.append(processed)
                    else:
                        # Final fallback
                        attachment_content.append({
                            "type": "text",
                            "text": f"FILE: {att.name} (type: {file_ext}) - Include in application appropriately"
                        })
                        print(f"✓ Added generic file: {att.name}")
                        
            except Exception as outer_error:
                print(f"❌ CRITICAL: Unexpected error processing {att.name}: {outer_error}")
                import traceback
                traceback.print_exc()
                attachment_content.append({
                    "type": "text",
                    "text": f"ATTACHMENT: {att.name} - Processing failed due to unexpected error"
                })
                continue
        
        print(f"📁 Processed {len(attachment_content)} attachments successfully")
        
        # ====================================================================
        # SUPERIOR PROMPT ENGINEERING (From Enterprise System)
        # ====================================================================
        
        # Build comprehensive system prompt
        system_prompt = _build_hybrid_system_prompt(is_round_two)
        
        # Build detailed user prompt with context analysis
        user_instruction = _build_hybrid_user_prompt(
            task_id, brief, checks, attachments_list, existing_code, is_round_two
        )
        
        # ====================================================================
        # QUALITY ASSURANCE CHECKS
        # ====================================================================
        
        # OCR-specific validation
        if any(word in brief.lower() for word in ['ocr', 'tesseract']):
            print("🔍 OCR Task Detected - Validating Tesseract.js requirements...")
            _validate_ocr_requirements()
        
        # Framework recommendation
        framework_suggestion = _suggest_framework_hybrid(brief.lower(), attachments_list)
        print(f"🏗️  Recommended Framework: {framework_suggestion}")
        
        # ====================================================================
        # LLM API CALL
        # ====================================================================
        
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user", 
                "content": [
                    {"type": "text", "text": user_instruction},
                    *attachment_content
                ]
            }
        ]
        
        print(f"🚀 Sending to GPT-4o with {len(attachments_list)} attachments...")
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            max_tokens=8000,
            temperature=0.6 if is_round_two else 0.7,
        )
        
        generated_text = response.choices[0].message.content
        print(f"✅ LLM generated {len(generated_text)} characters")
        
        # ====================================================================
        # ROBUST OUTPUT PARSING (From Enterprise System)
        # ====================================================================
        
        files = _parse_llm_output_hybrid(generated_text, task_id)
        
        # Validation for Round 2
        if is_round_two and existing_code:
            new_html = base64.b64decode(files["index.html"]).decode('utf-8')
            if len(new_html) < len(existing_code) * 0.8:
                print(f"⚠️  WARNING: Round 2 code is {len(new_html)} chars vs original {len(existing_code)} chars")
                print("⚠️  This suggests features may have been removed!")
            
            # Enhanced validation for specific frameworks
            if "React" in framework_suggestion and "React" not in new_html:
                print("⚠️  WARNING: React was recommended but not detected in output")
        
        # Final quality check
        _perform_quality_checks(files, brief)
        
        return files
        
    except Exception as e:
        print(f"❌ CRITICAL ERROR in hybrid LLM generation: {e}")
        import traceback
        traceback.print_exc()
        raise


def _build_hybrid_system_prompt(is_round_two: bool = False) -> str:
    """
    Build comprehensive system prompt combining enterprise knowledge with practical guidance.
    """
    
    base_system = """You are an EXPERT full-stack web developer with mastery of:

FRAMEWORKS & LIBRARIES:
- React, Vue, Angular, Svelte, Solid.js, Alpine.js, htmx, Astro
- Next.js, Nuxt, SvelteKit, SolidStart (meta-frameworks)  
- jQuery, Underscore, Lodash (utility libraries)
- D3.js, Chart.js, Plotly, ECharts, Three.js (visualization/3D)
- TensorFlow.js, Brain.js, ml.js (machine learning)
- Tesseract.js, Pixi.js, Babylon.js, Phaser (specialized processing)
- Zod, Yup, Joi (validation)
- Axios, Fetch API, TRPC (HTTP/RPC)
- Redux, Zustand, Pinia, Jotai, Recoil (state management)

CORE COMPETENCIES:
- ES6+/ES2024 (async/await, Promises, generators, destructuring)
- Web APIs (DOM, Canvas, WebGL, Web Workers, Service Workers)
- Streaming, chunking, pagination, lazy loading
- Error handling, retry logic, circuit breakers, rate limiting
- Image processing (filters, transformations, OCR, face detection)
- Data parsing (CSV, JSON, XML, YAML, Protocol Buffers)
- Real-time updates (WebSocket, Server-Sent Events, polling)
- Security (XSS prevention, CSRF tokens, Content-Security-Policy)
- Performance (code splitting, tree shaking, minification, caching)
- Accessibility (WCAG 2.1 AA, semantic HTML, ARIA, keyboard navigation)

CDN-BASED DEPENDENCIES (NO npm required):
- Bootstrap 5+, Tailwind, Material UI, Foundation, Bulma
- Font Awesome, Feather Icons, Material Icons
- highlight.js, prismjs (syntax highlighting)
- marked, turndown (markdown conversion)
- date-fns, day.js, luxon (date handling)
- validator.js, email-validator (validation)
- pdf-lib, jsPDF (PDF generation)
- zip.js, jszip (archive handling)
- crypto-js, tweetnacl (cryptography)

SPECIALIZED PROCESSING CAPABILITIES:
✅ OCR & Text Extraction: Tesseract.js v5 with createWorker(), recognize(), terminate()
✅ Image Processing: Canvas API, filters, transformations, face detection
✅ Data Visualization: D3.js, Chart.js, Plotly with responsive charts
✅ PDF Handling: pdf-lib for generation, PDF.js for display
✅ Machine Learning: TensorFlow.js for browser-based ML
✅ Real-time: WebSocket, Server-Sent Events, Socket.io
✅ File Processing: Drag-and-drop, chunked uploads, progress tracking

GUARANTEED DELIVERABLES:
1. Code works immediately in browser (no build step)
2. All dependencies loaded via CDN (jsDelivr, unpkg, cdnjs, esm.sh)
3. Responsive design (mobile-first, tested viewports)
4. Comprehensive error handling (network, parsing, user input)
5. Loading indicators and user feedback (spinners, progress, messages)
6. Graceful degradation (works without optional dependencies)
7. Professional UI (clean, modern, intuitive, accessible)
8. Well-commented code (explain complex logic)
9. README with setup, usage, troubleshooting

CRITICAL QUALITY REQUIREMENTS:
✓ Browser compatibility: Chrome, Firefox, Safari, Edge (last 2 versions)
✓ Zero external API calls (unless required by brief)
✓ No secrets/API keys in code (use environment variables or config)
✓ Data validation on all inputs (user, file, API)
✓ Large file handling (chunk processing, streaming)
✓ Memory efficiency (cleanup event listeners, release resources)
✓ Console warnings/errors fixed (clean DevTools)
✓ Tested on slow networks (3G simulation)

OUTPUT FORMAT REQUIREMENTS:
You MUST structure your response with these exact headers:

=== TECHNICAL ARCHITECTURE ===
[Brief technical overview]

=== FILE STRUCTURE ===  
[List files: index.html, app.js, styles.css, etc.]

=== EXTERNAL DEPENDENCIES ===
[All CDN links with versions]

=== IMPLEMENTATION ===
[Code divided into clear sections]

=== HTML FILE: index.html ===
[Complete HTML code]

=== JAVASCRIPT FILE: app.js ===  
[Complete JavaScript code (if separate)]

=== CSS FILE: styles.css ===
[Complete CSS code (if separate)]

=== README.md ===
[Complete documentation]

DO NOT output anything before "=== TECHNICAL ARCHITECTURE ===" or after "=== README.md ==="
"""
    
    if is_round_two:
        round_two_addon = """

ROUND 2 CRITICAL REQUIREMENTS:
🚨 PRESERVE EXISTING FUNCTIONALITY:
- Keep 100% of existing HTML elements (<button>, <input>, <div>, etc.)
- Keep 100% of existing JavaScript functions and event listeners  
- Keep 100% of existing CSS styles (both inline and separate)
- Keep 100% of existing data (arrays, objects, API responses)
- Keep 100% of existing state management logic

⚠️ MODIFICATION RULES:
1. ADD new features only - never remove or significantly refactor existing code
2. Merge new JavaScript into existing scripts (don't replace files)
3. Update HTML by adding new elements, not removing/replacing old ones
4. Extend CSS with new rules (don't override critical existing styles)
5. If Round 1 has hardcoded data (const salesData = [...]), preserve it exactly
6. If Round 1 uses a specific framework, continue using it (don't switch)
7. Test that Old Features + New Features work together seamlessly

📋 DATA INTEGRITY:
- If Round 1 embedded CSV/JSON in the HTML, keep it intact
- Extract and reuse existing data structures
- When adding features, supplement data, never replace it
- Maintain existing data types and structures
"""
        return base_system + round_two_addon
    
    return base_system


def _build_hybrid_user_prompt(
    task_id: str,
    brief: str,
    checks: List[str],
    attachments: List[Dict],
    existing_code: Optional[str] = None,
    is_round_two: bool = False
) -> str:
    """
    Build detailed user prompt combining context analysis with specific instructions.
    """
    
    # Enhanced brief analysis
    brief_lower = brief.lower()
    indicators = {
        "has_image": any(w in brief_lower for w in ["image", "photo", "picture", "png", "jpg", "ocr", "captcha", "vision"]),
        "has_data": any(w in brief_lower for w in ["csv", "json", "data", "table", "chart", "graph", "database"]),
        "has_form": any(w in brief_lower for w in ["form", "input", "submit", "validate", "form validation"]),
        "has_api": any(w in brief_lower for w in ["api", "fetch", "request", "endpoint", "http", "rest"]),
        "has_realtime": any(w in brief_lower for w in ["real-time", "websocket", "socket", "live", "stream"]),
        "has_auth": any(w in brief_lower for w in ["login", "auth", "password", "token", "user"]),
        "has_complex": any(w in brief_lower for w in ["algorithm", "complex", "compute", "optimize", "performance"]),
        "has_ocr": any(w in brief_lower for w in ["ocr", "tesseract", "text extraction", "captcha"]),
    }
    
    framework_suggestion = _suggest_framework_hybrid(brief_lower, attachments)
    
    if is_round_two and existing_code:
        instruction = f"""
TASK: {task_id}
ROUND: 2 (ENHANCEMENT) 
MODE: Preserve existing code + add new features

=== ROUND 1 CODE (MUST PRESERVE) ===
{existing_code[:6000]}
{"... [code truncated, preserve all of it]" if len(existing_code) > 6000 else ""}

=== NEW REQUIREMENTS FOR ROUND 2 ===
Brief: {brief}

Evaluation Checks (add these while keeping old checks):
{_format_checks_hybrid(checks)}

STRICT PRESERVATION RULES:
1. Do NOT rewrite Round 1 code from scratch
2. Do NOT remove or rename existing HTML elements
3. Do NOT change existing function signatures  
4. Do NOT refactor existing CSS (add new rules only)
5. Do NOT change existing data structures
6. ONLY add new JavaScript functions for new features
7. ONLY add new HTML elements below existing content
8. ONLY add new CSS rules (namespace new styles)

MERGE STRATEGY:
- If Round 1 uses Vanilla JS + Bootstrap → continue using it
- If Round 1 uses React → add new React components  
- If Round 1 uses Vue → add new Vue components
- If Round 1 uses custom code → add new custom code in same style

DATA HANDLING:
- Extract existing data from Round 1 HTML/JS
- Use it as base for new features
- Never discard or replace existing data
- If new data provided, merge with existing (union, not replace)
"""
    else:
        instruction = f"""
TASK: {task_id}  
ROUND: 1 (CREATION)
MODE: Build complete application from scratch

=== REQUIREMENTS ===
Brief: {brief}

Evaluation Checks (MUST PASS ALL):
{_format_checks_hybrid(checks)}

=== BRIEF ANALYSIS ===
Framework Recommendation: {framework_suggestion}
Requires: {', '.join([k.replace('has_', '') for k, v in indicators.items() if v])}

Attachments: {len(attachments)} files
- {_format_attachments_hybrid(attachments)}
"""
    
    # Enhanced dependencies section
    dependencies_section = _build_dependencies_section_hybrid(brief_lower, attachments)
    
    # Enhanced edge case handling
    edge_cases_section = _build_edge_cases_section_hybrid(indicators)
    
    # Enhanced attachment instructions
    attachment_instructions = _build_attachment_instructions_hybrid(attachments)
    
    main_instruction = f"""
{instruction}

=== TECHNICAL APPROACH ===
{dependencies_section}

{edge_cases_section}

=== CODING REQUIREMENTS ===
1. Self-contained: No npm, no build step, works in browser immediately
2. All external libraries loaded via CDN (jsDelivr, unpkg, cdnjs, esm.sh)
3. Responsive design: Works on mobile, tablet, desktop  
4. Error handling: Gracefully handle missing files, network errors, invalid input
5. User feedback: Loading states, progress indicators, error messages
6. Accessibility: Semantic HTML, ARIA labels, keyboard navigation
7. Performance: Efficient rendering, lazy loading for large datasets
8. Comments: Explain complex logic and important sections
9. Clean code: No console errors/warnings, proper formatting

=== OUTPUT SPECIFICATION ===
Generate exactly the files needed (no unnecessary files):
- index.html (always)
- app.js (if JavaScript is complex enough to separate)
- styles.css (if CSS is complex enough to separate)  
- README.md (always)

If using a framework like React/Vue, integrate it inline or via CDN imports.

{attachment_instructions}

=== ERROR HANDLING CHECKLIST ===
- [ ] Network errors (timeouts, CORS, 404, 500)
- [ ] File errors (corrupted data, missing files, wrong format)
- [ ] User input errors (invalid text, rejected files, edge cases)
- [ ] Browser compatibility (missing APIs, old syntax)
- [ ] Performance issues (large files, slow networks)
- [ ] State management (prevent race conditions, stale data)

START YOUR RESPONSE IMMEDIATELY WITH "=== TECHNICAL ARCHITECTURE ===" 
GENERATE THE APPLICATION NOW:
"""
    
    return main_instruction


# ====================================================================
# ENHANCED HELPER FUNCTIONS
# ====================================================================

def _decode_data_uri_hybrid(data_uri: str) -> Optional[str]:
    """Robust data URI decoding with comprehensive error handling."""
    try:
        if ',' not in data_uri:
            return None
        
        header, data = data_uri.split(',', 1)
        
        if 'base64' in header:
            decoded_bytes = base64.b64decode(data)
            try:
                return decoded_bytes.decode('utf-8')
            except UnicodeDecodeError:
                return decoded_bytes.decode('latin-1', errors='ignore')
        else:
            return unquote(data)
    except Exception as e:
        print(f"⚠️  Data URI decoding error: {e}")
        return None


def _process_generic_file_hybrid(name: str, url: str, file_ext: str) -> Optional[Dict]:
    """Process generic file types with specialized handling."""
    try:
        decoded = _decode_data_uri_hybrid(url)
        if not decoded:
            return None
            
        if file_ext in ['py', 'js', 'ts', 'html', 'xml', 'yaml', 'yml', 'txt']:
            return {
                "type": "text",
                "text": f"{file_ext.upper()} FILE: {name}\n{decoded[:5000]}"
            }
        elif file_ext == 'pdf' or url.startswith('data:application/pdf'):
            if ',' in url:
                data_part = url.split(',', 1)[1]
                pdf_bytes = base64.b64decode(data_part)
                size_kb = len(pdf_bytes) / 1024
                return {
                    "type": "text", 
                    "text": f"PDF FILE: {name} ({size_kb:.1f} KB)\nUse PDF.js for display or provide download link"
                }
        elif file_ext == 'ipynb':
            try:
                notebook = json.loads(decoded)
                code_cells = [
                    cell['source'] for cell in notebook.get('cells', [])
                    if cell.get('cell_type') == 'code' and cell.get('source')
                ]
                if code_cells:
                    code_preview = '\n\n'.join([''.join(cell) for cell in code_cells[:3]])
                    return {
                        "type": "text",
                        "text": f"JUPYTER NOTEBOOK: {name}\nCode cells preview:\n{code_preview[:5000]}"
                    }
            except:
                pass
                
        # Final fallback for any file type
        if decoded and len(decoded) < 10000:
            return {
                "type": "text",
                "text": f"FILE: {name} (type: {file_ext})\n{decoded[:5000]}"
            }
        else:
            return {
                "type": "text", 
                "text": f"FILE: {name} - Large file ({len(decoded) if decoded else 0} bytes), provide download link"
            }
            
    except Exception as e:
        print(f"⚠️  Generic file processing error for {name}: {e}")
        return None


def _suggest_framework_hybrid(brief_lower: str, attachments: List[Dict]) -> str:
    """Intelligent framework suggestion with OCR specialization."""
    
    score = {
        "vanilla": 0,
        "react": 0, 
        "vue": 0,
        "svelte": 0,
        "specialized": 0
    }
    
    # OCR-specific detection
    if any(w in brief_lower for w in ["ocr", "tesseract", "text extraction"]):
        score["specialized"] += 3
        score["vanilla"] += 1  # Tesseract.js works best with vanilla
    
    # Vanilla JS indicators
    if any(w in brief_lower for w in ["simple", "basic", "todo", "counter", "form"]):
        score["vanilla"] += 2
    if len(attachments) < 2:
        score["vanilla"] += 1
    
    # React indicators
    if any(w in brief_lower for w in ["component", "reusable", "state management", "complex"]):
        score["react"] += 2
    if any(w in brief_lower for w in ["spa", "single page", "interactive"]):
        score["react"] += 1
    
    # Specialized libraries
    if any(w in brief_lower for w in ["chart", "graph", "visualization", "d3"]):
        score["specialized"] += 2
    if any(w in brief_lower for w in ["3d", "webgl", "canvas"]):
        score["specialized"] += 2
    if any(w in brief_lower for w in ["ml", "tensorflow", "machine learning"]):
        score["specialized"] += 2
    
    winner = max(score, key=score.get)
    
    suggestions = {
        "vanilla": "Vanilla JavaScript (ES6+) with Bootstrap - lightweight and straightforward",
        "react": "React via CDN (using UMD) - good for complex state and reusability", 
        "vue": "Vue 3 via CDN - simple, reactive, and approachable",
        "svelte": "Svelte via CDN - performant and minimal overhead",
        "specialized": "Specialized libraries (Tesseract.js, D3, Three.js, TensorFlow.js) + vanilla JS"
    }
    
    return suggestions.get(winner, "Vanilla JavaScript")


def _validate_ocr_requirements():
    """Validate OCR-specific requirements and provide guidance."""
    print("""
🔍 OCR REQUIREMENTS VALIDATION:
✓ Use Tesseract.js v5.0.4+ (latest stable)
✓ Implement createWorker() with proper language config
✓ Use recognize() with image element or canvas
✓ Always call terminate() to cleanup workers
✓ Handle progress updates with user feedback
✓ Support multiple image formats (PNG, JPG, WebP)
✓ Implement error handling for failed recognition
✓ Provide text cleanup and formatting options
""")


def _perform_quality_checks(files: Dict[str, str], brief: str):
    """Perform final quality assurance checks before deployment."""
    print("🔍 Performing quality checks...")
    
    if "index.html" in files:
        html_content = base64.b64decode(files["index.html"]).decode('utf-8')
        
        # Check for common issues
        if "<!DOCTYPE html>" not in html_content:
            print("⚠️  WARNING: Missing DOCTYPE declaration")
            
        if 'tesseract' in brief.lower() and 'Tesseract' not in html_content:
            print("⚠️  WARNING: OCR task but Tesseract.js not detected")
            
        if 'chart' in brief.lower() and 'Chart' not in html_content:
            print("⚠️  WARNING: Chart task but Chart.js not detected")
    
    print("✅ Quality checks completed")


def _format_checks_hybrid(checks: List[str]) -> str:
    return "\n".join([f"  □ {check}" for check in checks])


def _format_attachments_hybrid(attachments: List[Dict]) -> str:
    if not attachments:
        return "None"
    return "\n".join([f"  - {att.get('name', 'unknown')}" for att in attachments])


def _build_dependencies_section_hybrid(brief_lower: str, attachments: List[Dict]) -> str:
    """Build enhanced dependencies section with OCR support."""
    
    dependencies = {
        "Bootstrap": "https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css",
        "Tesseract.js": "https://cdn.jsdelivr.net/npm/tesseract.js@5.0.4/dist/tesseract.min.js",
        "Chart.js": "https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.min.js",
        "D3.js": "https://cdn.jsdelivr.net/npm/d3@7.8.5/+esm",
        "Papa Parse": "https://cdn.jsdelivr.net/npm/papaparse@5.4.1/papaparse.min.js",
        "Axios": "https://cdn.jsdelivr.net/npm/axios@1.6.0/dist/axios.min.js",
        "TensorFlow.js": "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.11.0/dist/tf.min.js",
    }
    
    selected = ["Bootstrap"]  # Always include Bootstrap
    
    # OCR-specific dependencies
    if any(w in brief_lower for w in ["ocr", "tesseract", "text extraction"]):
        selected.append("Tesseract.js")
    
    # Visualization dependencies
    if any(w in brief_lower for w in ["chart", "graph", "visualization"]):
        selected.extend(["Chart.js", "D3.js"])
    
    # Data processing dependencies
    if any(w in brief_lower for w in ["csv", "data", "table"]):
        selected.append("Papa Parse")
    
    # ML dependencies
    if any(w in brief_lower for w in ["ml", "tensorflow", "machine learning"]):
        selected.append("TensorFlow.js")
    
    dep_lines = [f"  - {dep}: {dependencies[dep]}" for dep in selected if dep in dependencies]
    
    return f"""Dependencies and CDN Links:
{chr(10).join(dep_lines)}

All libraries are loaded via CDN (jsDelivr, unpkg).
No npm or build step required.
Code works immediately in browser."""


def _build_edge_cases_section_hybrid(indicators: Dict[str, bool]) -> str:
    """Build enhanced edge case handling with OCR specialization."""
    
    edge_cases = []
    
    if indicators["has_ocr"]:
        edge_cases.append("""
OCR/TEXT EXTRACTION:
- Use Tesseract.js v5.0.4+ with createWorker() API
- Implement progress tracking for long recognition tasks
- Handle multiple languages (eng+ by default)
- Clean extracted text (remove extra whitespace, fix line breaks)
- Support image preprocessing (grayscale, contrast adjustment)
- Handle large images (resize if needed for performance)
- Provide download option for extracted text
- Validate image quality before processing""")
    
    if indicators["has_image"]:
        edge_cases.append("""
IMAGE HANDLING:
- Validate image before processing (check MIME type, dimensions)
- Handle corrupted images gracefully (show error message)
- Display loading indicator during processing
- Support drag-and-drop file upload
- Preview image before processing
- Handle large images (chunk if needed)""")
    
    if indicators["has_data"]:
        edge_cases.append("""
DATA HANDLING:
- Parse CSV with various delimiters (comma, semicolon, tab)
- Handle JSON with BOM (byte order mark)
- Validate data before display
- Handle large datasets (pagination, virtualization)
- Support export to CSV/JSON
- Handle missing/null values gracefully""")
    
    if not edge_cases:
        edge_cases.append("General error handling and user feedback.")
    
    return "EDGE CASE HANDLING:\n" + "\n".join(edge_cases)


def _build_attachment_instructions_hybrid(attachments: List[Dict]) -> str:
    """Build enhanced attachment instructions."""
    if not attachments:
        return "No attachments provided."
    
    instructions = ["ATTACHMENT USAGE:"]
    
    for att in attachments:
        name = att.get("name", "unknown")
        url = att.get("url", "")
        
        if "data:image" in url:
            instructions.append(f"- {name}: Embed as data URI in <img> tag. Display in UI.")
        elif "data:text/csv" in url or name.endswith(".csv"):
            instructions.append(f"- {name}: Parse CSV data. Display in table or use for chart.")
        elif "data:application/json" in url or name.endswith(".json"):
            instructions.append(f"- {name}: Parse JSON data. Integrate into application logic.")
        elif "data:text/plain" in url or name.endswith(".txt"):
            instructions.append(f"- {name}: Display as text. Use for documentation or reference.")
        else:
            instructions.append(f"- {name}: Include in application as reference or data source.")
    
    return "\n".join(instructions)


def _parse_llm_output_hybrid(generated_text: str, task_id: str) -> Dict[str, str]:
    """Robust LLM output parsing with multiple fallback strategies."""
    files = {}
    
    # Strategy 1: Section headers (enterprise method)
    sections = {}
    current_section = None
    current_content = []
    
    for line in generated_text.split('\n'):
        if line.startswith('=== ') and line.endswith('==='):
            if current_section:
                sections[current_section] = '\n'.join(current_content).strip()
            current_section = line.strip('= ').strip()
            current_content = []
        elif current_section:
            current_content.append(line)
    
    if current_section:
        sections[current_section] = '\n'.join(current_content).strip()
    
    # Extract files from sections
    file_mapping = {
        "HTML FILE: index.html": "index.html",
        "JAVASCRIPT FILE: app.js": "app.js", 
        "CSS FILE: styles.css": "styles.css",
        "README.md": "README.md",
    }
    
    for header, filename in file_mapping.items():
        if header in sections:
            content = sections[header]
            if content:
                files[filename] = base64.b64encode(content.encode()).decode()
                print(f"✓ Extracted {filename} from sections ({len(content)} chars)")
    
    # Strategy 2: Code blocks (fallback)
    if not files:
        patterns = [
            (r'```html\n(.*?)\n```', 'index.html', re.DOTALL),
            (r'```javascript\n(.*?)\n```', 'app.js', re.DOTALL),
            (r'```css\n(.*?)\n```', 'styles.css', re.DOTALL),
            (r'```markdown\n(.*?)\n```', 'README.md', re.DOTALL),
        ]
        
        for pattern, filename, flags in patterns:
            match = re.search(pattern, generated_text, flags)
            if match and filename not in files:
                content = match.group(1).strip()
                if content:
                    files[filename] = base64.b64encode(content.encode()).decode()
                    print(f"✓ Extracted {filename} from code block")
    
    # Strategy 3: Raw detection (final fallback)
    if "index.html" not in files:
        html_match = re.search(r'<!DOCTYPE html>.*?</html>', generated_text, re.DOTALL | re.IGNORECASE)
        if html_match:
            content = html_match.group(0).strip()
            files["index.html"] = base64.b64encode(content.encode()).decode()
            print(f"✓ Extracted index.html from raw HTML detection")
    
    # Ensure minimum files exist
    if not files:
        raise ValueError("No files could be extracted from LLM output")
    
    if "README.md" not in files:
        readme = f"# {task_id}\n\nAuto-generated application using hybrid enterprise system."
        files["README.md"] = base64.b64encode(readme.encode()).decode()
        print("✓ Generated fallback README.md")
    
    return files


# Export for use in main.py
__all__ = ['_llm_generate_code_hybrid']