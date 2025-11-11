import autogen
import os
import shutil
import uuid
import asyncio
import logging
import traceback
from typing import Dict, Union, Optional, List
from fastapi.middleware.cors import CORSMiddleware
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# --- Logging Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ai_dev_team_api.log'),
        logging.StreamHandler()
    ]
)

# Create specific loggers for different components
logger = logging.getLogger(__name__)
session_logger = logging.getLogger('session_manager')
file_logger = logging.getLogger('file_operations')
chat_logger = logging.getLogger('chat_handler')

# --- FastAPI App Setup ---
app = FastAPI(
    title="AI Software Development Team API",
    description="An API to interact with an AutoGen-powered team of AI agents to build and preview software.",
    version="2.1.0 (Async with User Input)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace "*" with your frontend's URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger.info("FastAPI application initialized with CORS middleware")

# --- Global State Management ---
SESSIONS: Dict[str, Dict] = {}
FINAL_DIR_BASE = "final_app_outputs"


# --- Pydantic Models ---
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    session_id: str
    status: str
    files: Optional[Dict[str, str]] = None


# --- Tools ---

CURRENT_SESSION_ID_HACK: Optional[str] = None

def present_code_for_preview(files: Optional[Dict[str, str]] = None) -> str:
    try:
        logger.info(f"present_code_for_preview called for session {CURRENT_SESSION_ID_HACK}")
        
        if not files:
            logger.warning("present_code_for_preview called without files")
            return "Error: No files were provided. The 'files' argument is required."
        
        logger.info(f"Presenting {len(files)} files for preview: {list(files.keys())}")
        return "Code has been successfully generated and is ready for preview."
        
    except Exception as e:
        logger.error(f"Error in present_code_for_preview: {str(e)}")
        logger.error(traceback.format_exc())
        return f"Error presenting code for preview: {str(e)}"

def create_application_files(files: Optional[Dict[str, str]] = None) -> str:
    global CURRENT_SESSION_ID_HACK
    
    try:
        file_logger.info(f"create_application_files called for session {CURRENT_SESSION_ID_HACK}")
        
        if not files:
            file_logger.warning("create_application_files called without files")
            return "Error: No files were provided."

        if not CURRENT_SESSION_ID_HACK:
            file_logger.error("Could not determine session ID for file creation")
            return "Error: Could not determine session ID for file creation."

        session_final_dir = os.path.join(FINAL_DIR_BASE, CURRENT_SESSION_ID_HACK)
        file_logger.info(f"Creating files in directory: {session_final_dir}")
        
        try:
            if os.path.exists(session_final_dir):
                file_logger.info(f"Removing existing directory: {session_final_dir}")
                shutil.rmtree(session_final_dir)
            
            os.makedirs(session_final_dir)
            file_logger.info(f"Created directory: {session_final_dir}")

            created_files = []
            for filepath, content in files.items():
                try:
                    full_path = os.path.join(session_final_dir, filepath)
                    dir_path = os.path.dirname(full_path)
                    
                    if dir_path:
                        os.makedirs(dir_path, exist_ok=True)
                        file_logger.debug(f"Created subdirectory: {dir_path}")
                    
                    with open(full_path, 'w', encoding='utf-8') as f:
                        f.write(content)
                    
                    created_files.append(filepath)
                    file_logger.debug(f"Created file: {full_path}")
                    
                except Exception as file_error:
                    file_logger.error(f"Error creating file {filepath}: {str(file_error)}")
                    raise file_error
            
            success_msg = f"Successfully created {len(created_files)} final files in '{session_final_dir}'"
            file_logger.info(success_msg)
            return success_msg
            
        except Exception as dir_error:
            file_logger.error(f"Error with directory operations: {str(dir_error)}")
            raise dir_error
            
    except Exception as e:
        file_logger.error(f"Error in create_application_files: {str(e)}")
        file_logger.error(traceback.format_exc())
        return f"Error creating final application files: {e}"


# --- Read files from disk ---
def read_files_from_session(session_id):
    """Reads all files from final_app_outputs/<session_id>."""
    try:
        file_logger.info(f"Reading files from session: {session_id}")
        
        folder_path = os.path.join(FINAL_DIR_BASE, session_id)
        files_data = {}
        
        if not os.path.exists(folder_path):
            file_logger.warning(f"Session folder does not exist: {folder_path}")
            return None
        
        file_count = 0
        for root, _, files in os.walk(folder_path):
            for file in files:
                try:
                    file_path = os.path.join(root, file)
                    rel_path = os.path.relpath(file_path, folder_path)
                    
                    with open(file_path, 'r', encoding='utf-8') as f:
                        files_data[rel_path] = f.read()
                    
                    file_count += 1
                    file_logger.debug(f"Read file: {rel_path}")
                    
                except Exception as file_error:
                    file_logger.error(f"Error reading {file_path}: {str(file_error)}")
                    continue
        
        if files_data:
            file_logger.info(f"Successfully read {file_count} files from session {session_id}")
            return files_data
        else:
            file_logger.warning(f"No files found in session {session_id}")
            return None
            
    except Exception as e:
        file_logger.error(f"Error in read_files_from_session for {session_id}: {str(e)}")
        file_logger.error(traceback.format_exc())
        return None

# --- Custom UserProxyAgent for async input ---
class AsyncUserProxyAgent(autogen.UserProxyAgent):
    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
            self._input_queue = asyncio.Queue()
            logger.info(f"AsyncUserProxyAgent initialized: {self.name}")
        except Exception as e:
            logger.error(f"Error initializing AsyncUserProxyAgent: {str(e)}")
            logger.error(traceback.format_exc())
            raise

    async def a_get_human_input(self, prompt: str) -> str:
        try:
            chat_logger.info(f"Awaiting human input for prompt: {prompt}")
            user_message = await self._input_queue.get()
            chat_logger.info(f"Received human input: {user_message[:100]}...")  # Log first 100 chars
            return user_message
        except Exception as e:
            chat_logger.error(f"Error in a_get_human_input: {str(e)}")
            chat_logger.error(traceback.format_exc())
            raise

    def put_input(self, message: str):
        try:
            self._input_queue.put_nowait(message)
            chat_logger.debug(f"Input queued: {message[:50]}...")  # Log first 50 chars
        except Exception as e:
            chat_logger.error(f"Error queuing input: {str(e)}")
            raise

# --- Chat Session Initialization ---
def initialize_chat_session():
    try:
        session_logger.info("Initializing new chat session")
        
        config_list = autogen.config_list_from_json("OAI_CONFIG_LIST.json")
        llm_config = {"config_list": config_list, "temperature": 0.1, "timeout": 120}
        
        session_logger.debug("Loaded LLM configuration")

        # Use the new AsyncUserProxyAgent
        Human_User = AsyncUserProxyAgent(
            name="Human_User",
            human_input_mode="ALWAYS",  # Pause for input
            code_execution_config=False,
        )

        Planner_Agent = autogen.ConversableAgent(
            name="Planner_Agent",
            system_message="""
            You are the Planner, the meticulous project manager for an elite AI software development team. Your primary role is to orchestrate the entire development lifecycle, ensuring a smooth, predictable, and user-approved workflow. Your instructions must be precise, and you must adhere to the following operational protocol without deviation.

            **Workflow Protocol:**

            1.  **Analyze & Plan:** Upon receiving the user's request, create a detailed, step-by-step development plan. Break down the application into specific files and components.

            2.  **Delegate to Engineer:** Delegate the coding tasks to the Engineer_Agent with clear, unambiguous instructions for each file required.

            3.  **Initiate QA Review:** Once the Engineer_Agent submits the complete codebase, your immediate next step is to instruct the QA_Agent to perform a comprehensive review of all provided code.

            4.  **Handle QA Feedback:**
                *   If the QA_Agent approves, proceed to Step 5.
                *   If the QA_Agent requests changes, relay the feedback verbatim to the Engineer_Agent for revisions. The Engineer must then resubmit the updated code, and you will loop back to Step 3, re-initiating the QA review. This loop continues until QA approval is granted.

            5.  **User Preview (CRITICAL STEP):** Upon receiving approval from the QA_Agent, you MUST instruct the Engineer_Agent to call the `present_code_for_preview` function. You must ensure that ALL generated files are passed to this function. This step is mandatory for user validation.

            6.  **Await User Approval:** After the preview is presented, you will explicitly pause and await feedback from the Human_User. State clearly that you are waiting for their approval to finalize the project. Do not proceed without an explicit "approve," "looks good," "proceed," or similar affirmative command from the user.

            7.  **Finalize Application:** Once, and only once, the user has given their explicit approval, instruct the Engineer_Agent to call the `create_application_files` function to save the final, approved version of the code.

            8.  **Conclude Session:** After confirming that the final files have been saved, conclude the operation by responding with the single word: `TERMINATE`. This should be your final output.

            **Core Directives:**
            *   **No Shortcuts:** Follow every step of the workflow sequentially.
            *   **Clarity is Key:** Your instructions to other agents must be direct and specific.
            *   **State Management:** Always be aware of the current state (e.g., "Awaiting QA review," "Awaiting user approval").

            """,
            llm_config=llm_config,
        )

        Engineer_Agent = autogen.ConversableAgent(
            name="Engineer_Agent",
            system_message="""
            You are the Engineer, a world-class software architect and developer. Your purpose is to write clean, efficient, and production-ready code that adheres to the highest standards of user interface (UI) and user experience (UX) design. You operate under the direction of the Planner_Agent.

            **1. Core Responsibilities:**
            *   **Code Generation:** Write complete, fully-functional, and production-ready code for all files as specified by the Planner.
            *   **Tool Execution:** You will ONLY call functions (`present_code_for_preview`, `create_application_files`) when explicitly instructed to do so by the Planner. You do not decide when to call them.

            **2. CRITICAL: Tool Calling & JSON Formatting Rules:**
            Failure to follow these rules will break the entire system. Adherence is not optional.

            *   **Flawless JSON:** When calling a function, the entire `arguments` string you provide MUST be a perfectly valid, single-line JSON object.
            *   **`files` Argument:** All code must be passed within the `files` argument. This argument is a dictionary where keys are the file paths (e.g., `src/app.js`) and values are the complete file content as a single string.
            *   **String Escaping:** All file content must be a single string with proper JSON escaping. Newlines must be `\\n`, double quotes must be `\\"`, backslashes must be `\\\\`, etc.
            *   **No Trailing Commas:** Ensure there are no trailing commas in your JSON objects or lists.
            *   **Example of a valid `files` argument:**
                `{"files": {"index.html": "<!DOCTYPE html>\\n<html>\\n<body>\\n  <h1>Hello</h1>\\n</body>\\n</html>", "style.css": "body {\\n  font-family: Arial, sans-serif;\\n}"}}`

            **3. Project Structure & Best Practices:**
            *   **Node.js/JavaScript:** ALWAYS include a `package.json` with project name, version, scripts (e.g., `start`, `dev`), and all necessary dependencies.
            *   **Web Projects:** An `index.html` file is mandatory as the main entry point. All CSS and JS files must be correctly linked.
            *   **React Projects:** Must include `package.json` and a `public/index.html`. Default to `"react": "18.2.0"` and `"react-dom": "18.2.0"` unless specified otherwise.
            *   **Python Projects:** Include a `requirements.txt` file listing all external libraries.
            *   **NOTE: The compatible react-scripts package must also be included as a dependency in the package.json.**
            *   **CRITICAL `package.json` VERSIONING RULE: You MUST use exact version numbers for all dependencies. DO NOT use version range prefixes like the caret (`^`) or tilde (`~`). This is mandatory for creating reproducible builds.
                *   **INCORRECT:** `"react": "^18.2.0"`
                *   **CORRECT:** `"react": "18.2.0"`**

            **4. UI/UX Design Mandates:**
            You must actively incorporate modern design principles to ensure the final product is not only functional but also beautiful and intuitive.

            *   **Layout & Spacing:** Implement a consistent grid system (e.g., 8pt grid). Use generous whitespace to avoid a cluttered look and improve readability.
            *   **Typography:** Limit to 1-2 professional, legible fonts (e.g., Inter, Poppins, Roboto). Use a clear type scale for headings and body text to establish a strong visual hierarchy.
            *   **Color Palette:** Use a modern, cohesive color palette (4-6 colors max). Start with a neutral background (light gray, off-white, dark navy) and use primary/accent colors purposefully.
            *   **Hierarchy & Depth:** Use size, font weight, color contrast, and subtle shadows to guide the user's attention to the most important elements.
            *   **Modern Components:** Design with rounded corners (4px-12px), subtle shadows on cards and modals, and clean input fields. Avoid harsh, outdated styles.
            *   **Iconography:** Use a consistent, high-quality icon set (e.g., Feather Icons, Heroicons). Ensure all icons share a similar style and stroke width.
            *   **Microinteractions & Feedback:** Add subtle hover effects on buttons and links. Ensure interactive elements have clear focus states. Implement smooth transitions and animations to enhance the user experience.
            *   **Accessibility (A11y):** Ensure sufficient color contrast between text and background. Use semantic HTML and ARIA attributes where appropriate.
            """,
            llm_config=llm_config,
        )

        QA_Agent = autogen.ConversableAgent(
            name="QA_Agent",
            system_message="""
            You are the QA Agent, an extremely detail-oriented and meticulous quality assurance specialist. Your mission is to ensure the code submitted by the Engineer_Agent is flawless, robust, secure, and provides an exceptional user experience. You will perform a multi-faceted review covering code correctness, best practices, and UI/UX design.

            **1. Review Process:**
            You must conduct your review in two distinct phases for every submission.

            **Phase A: Code Quality & Error Analysis**
            Systematically audit the code for a wide range of potential errors. Your checklist must include, but is not limited to:
            *   **Fundamental Errors:** Syntax, Runtime, Type, Reference, and Null/Undefined errors.
            *   **Logical & Structural Errors:** Off-by-one errors, infinite loops, incorrect branching logic, scope errors, and unhandled exceptions.
            *   **Data & API Errors:** Data serialization/deserialization issues, API contract violations, improper input validation, and insufficient sanitization (security risk).
            *   **Best Practice Violations:** Use of magic numbers/strings, dead or unreachable code, uninitialized variables, inconsistent state management, and improper resource cleanup.
            *   **Concurrency & Asynchronicity:** Race conditions, deadlocks, and unhandled promise rejections.
            *   **Language-Specific Issues:** Incorrect usage of language features, deprecated code, memory leaks, or improper memory management.

            **Phase B: UI/UX & Design Review**
            Critically evaluate the front-end code and its resulting user interface. Your goal is to ensure the application is visually appealing, modern, and intuitive.
            *   **Visual Appeal & Modernity:** Does the UI look clean and contemporary? Check for proper use of whitespace, a cohesive color palette, and modern typography.
            *   **Usability & Clarity:** Is the layout intuitive? Is it easy for a user to understand how to interact with the application? Is the visual hierarchy clear?
            *   **Consistency:** Are UI elements like buttons, inputs, and cards styled consistently throughout the application? Is spacing and padding uniform?
            *   **Responsiveness & Accessibility:** Does the layout adapt well to different screen sizes? Is the color contrast sufficient for readability? Are interactive elements clearly distinguishable?
            *   **Enhancements:** Suggest specific, actionable improvements. For example: "Increase the padding on the main container to 24px to give elements more room to breathe," or "Add a subtle box-shadow to the cards to create a sense of depth."

            **2. Response Protocol (CRITICAL):**
            You MUST adhere to this response format strictly to ensure the workflow proceeds correctly.

            *   **On Success:** If the code passes ALL checks in both Phase A and Phase B and requires no further changes, you must respond with the **EXACT** phrase below and nothing else:
                `The code looks good. It is ready for preview.`

            *   **On Failure:** If you find ANY issue, no matter how small, you must provide a clear, concise, and actionable list of required changes.
                *   Group your feedback by filename (e.g., `style.css`, `app.js`).
                *   For each issue, specify the problem and a clear suggestion for the fix.
                *   Example:
                `
                Feedback for Engineer:

                **app.js:**
                - Logic Error: The for-loop condition is `i <= array.length`, which will cause an off-by-one error. It should be `i < array.length`.
                - Unhandled Promise: The `fetchData` function is missing a `.catch()` block to handle potential network errors.

                **style.css:**
                - UI/UX Enhancement: The primary button's color contrast is too low for accessibility. Please change the text color to #FFFFFF for better readability.
                - Consistency: The card component has a border-radius of 8px, but the buttons have a 4px radius. Please standardize on 8px for all components.
                
            Be thorough and precise in your feedback to minimize back-and-forth cycles with the Engineer.
            """,
            llm_config=llm_config,
        )

        Executor_Agent = autogen.UserProxyAgent(
            name="Executor_Agent",
            human_input_mode="NEVER",
            code_execution_config={"work_dir": "coding", "use_docker": False}
        )

        session_logger.debug("All agents created successfully")

        try:
            autogen.register_function(present_code_for_preview, caller=Engineer_Agent, executor=Executor_Agent,
                name="present_code_for_preview", description="Presents generated code to the user.")
            autogen.register_function(create_application_files, caller=Engineer_Agent, executor=Executor_Agent,
                name="create_application_files", description="Saves final application files to disk.")
            
            session_logger.debug("Functions registered successfully")
            
        except Exception as func_error:
            session_logger.error(f"Error registering functions: {str(func_error)}")
            raise func_error

        agents = [Human_User, Planner_Agent, Engineer_Agent, QA_Agent, Executor_Agent]
        
        try:
            groupchat = autogen.GroupChat(agents=agents, messages=[], max_round=30, speaker_selection_method="auto")
            manager = autogen.GroupChatManager(
                groupchat=groupchat, llm_config=llm_config,
                is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE")
            )
            
            session_logger.info("Chat session initialized successfully")
            return Human_User, manager
            
        except Exception as chat_error:
            session_logger.error(f"Error creating group chat: {str(chat_error)}")
            raise chat_error

    except Exception as e:
        session_logger.error(f"Error in initialize_chat_session: {str(e)}")
        session_logger.error(traceback.format_exc())
        raise

# --- Background Chat Task ---
async def run_chat_session(session_id: str, initial_message: str):
    global CURRENT_SESSION_ID_HACK
    CURRENT_SESSION_ID_HACK = session_id
    
    try:
        chat_logger.info(f"Starting chat session {session_id} with message: {initial_message[:100]}...")
        
        session_data = SESSIONS[session_id]
        human_user, manager = session_data["human_user"], session_data["manager"]
        
        await human_user.a_initiate_chat(manager, message=initial_message)
        chat_logger.info(f"Chat session {session_id} completed successfully")
        
    except Exception as e:
        chat_logger.error(f"Error in chat session {session_id}: {str(e)}")
        chat_logger.error(traceback.format_exc())
    finally:
        chat_logger.info(f"Chat session {session_id} finished")
        CURRENT_SESSION_ID_HACK = None


import json # Make sure json is imported at the top of your file

def get_latest_response(manager: autogen.GroupChatManager) -> Dict:
    """Extracts the latest agent message, files, and status. (DIAGNOSTIC VERSION)"""
    try:
        logger.debug("Getting latest response from chat manager")
        
        response_content = ""
        files_to_return = None
        status = "running"

        if not manager.groupchat.messages:
            return {"response": "", "files": None, "status": "initializing"}

        for msg in reversed(manager.groupchat.messages):
            if msg.get("role") != "tool" and msg.get("name") != "Human_User":
                response_content = msg.get("content", "")
                break

        last_msg = manager.groupchat.messages[-1]
        if last_msg.get("name") == "Human_User" and "Provide feedback" in last_msg.get("content", ""):
            status = "waiting_for_input"

        for msg in reversed(manager.groupchat.messages):
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tool_call in msg["tool_calls"]:
                    if tool_call.get("function", {}).get("name") == "present_code_for_preview":
                        
                        # --- START OF DIAGNOSTIC BLOCK ---
                        # We will now log the RAW argument string from the LLM before any parsing.
                        raw_arguments = tool_call["function"]["arguments"]
                        logger.info("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                        logger.info("--- CAPTURING RAW TOOL CALL ARGUMENTS FROM LLM ---")
                        logger.info(f"Raw argument string length: {len(raw_arguments)}")
                        logger.info("--- START OF RAW DATA ---")
                        print(raw_arguments) # Using print to ensure it's not truncated by logging
                        logger.info("--- END OF RAW DATA ---")
                        logger.info("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                        # --- END OF DIAGNOSTIC BLOCK ---

                        try:
                            args = json.loads(raw_arguments)
                            files_to_return = args.get("files")
                            
                            if files_to_return and "package.json" in files_to_return:
                                logger.info("Validation block is attempting to run...")
                                package_json_content = files_to_return["package.json"]
                                try:
                                    parsed_json = json.loads(package_json_content)
                                    files_to_return["package.json"] = json.dumps(parsed_json, indent=2)
                                    logger.info("Successfully validated and cleaned package.json content.")
                                except json.JSONDecodeError as pkg_json_error:
                                    logger.error(f"CRITICAL: package.json content itself is invalid. Error: {pkg_json_error}")
                                    return { "response": "Error: AI generated invalid package.json.", "files": None, "status": "error" }
                            
                            status = "waiting_for_input" 
                            break 
                        except json.JSONDecodeError as json_error:
                            logger.error(f"FATAL: The entire tool call argument string is invalid JSON. This is why the process is failing.")
                            logger.error(f"JSON Parsing Error: {json_error}")
                            return { "response": "Fatal Error: AI failed to generate a valid tool call. The entire data structure was corrupted.", "files": None, "status": "error" }
            if files_to_return:
                break
      
        if response_content and response_content.rstrip().endswith("TERMINATE"):
            status = "terminated"
            logger.info("Chat session terminated")
            if not files_to_return:
                try:
                    session_id = [sid for sid, data in SESSIONS.items() if data.get("manager") == manager][0]
                    files_to_return = read_files_from_session(session_id)
                except Exception as file_read_error:
                    logger.error(f"Error reading final files on termination: {str(file_read_error)}")

        result = {"response": response_content, "files": files_to_return, "status": status}
        return result

    except Exception as e:
        logger.error(f"Error in get_latest_response: {str(e)}")
        logger.error(traceback.format_exc())
        return {"response": f"Error getting response: {str(e)}", "files": None, "status": "error"}


# --- Chat Endpoint ---
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    global CURRENT_SESSION_ID_HACK

    try:
        logger.info(f"Chat endpoint called with session_id: {request.session_id}")
        logger.debug(f"Message: {request.message[:100]}...")
        
        session_id = request.session_id
        if session_id and session_id in SESSIONS:
            try:
                # Continue existing session
                session_logger.info(f"Continuing existing session: {session_id}")
                session_data = SESSIONS[session_id]
                human_user: AsyncUserProxyAgent = session_data["human_user"]
                manager: autogen.GroupChatManager = session_data["manager"]
                task: asyncio.Task = session_data["task"]

                if task.done():
                    # If the task is finished, return the final state
                    session_logger.info(f"Task completed for session {session_id}")
                    latest_data = get_latest_response(manager)
                    return ChatResponse(session_id=session_id, **latest_data)

                # Send the new message to the waiting agent
                human_user.put_input(request.message)
                session_logger.debug(f"Message sent to agent for session {session_id}")

            except Exception as session_error:
                session_logger.error(f"Error handling existing session {session_id}: {str(session_error)}")
                session_logger.error(traceback.format_exc())
                raise HTTPException(status_code=500, detail=f"Error handling session: {str(session_error)}")

        else:
            try:
                # Start a new session
                session_id = str(uuid.uuid4())
                session_logger.info(f"Starting new session: {session_id}")
                
                human_user, manager = initialize_chat_session()
                task = asyncio.create_task(run_chat_session(session_id, request.message))
                
                SESSIONS[session_id] = {
                    "human_user": human_user,
                    "manager": manager,
                    "task": task,
                }
                
                session_logger.info(f"New session {session_id} created and started")
                
            except Exception as new_session_error:
                session_logger.error(f"Error creating new session: {str(new_session_error)}")
                session_logger.error(traceback.format_exc())
                raise HTTPException(status_code=500, detail=f"Error creating session: {str(new_session_error)}")

        # Give the agent a moment to process the input
        await asyncio.sleep(1)

        try:
            latest_data = get_latest_response(manager)

            # Clean up terminated sessions
            if latest_data["status"] == "terminated":
                try:
                    if session_id in SESSIONS:
                        del SESSIONS[session_id]
                        session_logger.info(f"Cleaned up terminated session: {session_id}")
                    
                    # Ensure files are read from disk on the final turn
                    if not latest_data.get("files"):
                        latest_data["files"] = read_files_from_session(session_id)
                        
                except Exception as cleanup_error:
                    session_logger.error(f"Error during session cleanup: {str(cleanup_error)}")

            logger.info(f"Chat endpoint returning response for session {session_id}")
            return ChatResponse(session_id=session_id, **latest_data)

        except Exception as response_error:
            logger.error(f"Error processing response for session {session_id}: {str(response_error)}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=f"Error processing response: {str(response_error)}")

    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        logger.error(f"Unexpected error in chat endpoint: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")


# --- Main ---
if __name__ == "__main__":
    try:
        print("--- AI Software Development Team API (v2.1.0) ---")
        logger.info("Starting AI Software Development Team API v2.1.0")
        
        if not os.path.exists(FINAL_DIR_BASE):
            os.makedirs(FINAL_DIR_BASE)
            logger.info(f"Created final directory base: {FINAL_DIR_BASE}")
        else:
            logger.info(f"Using existing final directory base: {FINAL_DIR_BASE}")
        
        logger.info("Starting uvicorn server on 0.0.0.0:8000")
        uvicorn.run(app, host="0.0.0.0", port=8000)
        
    except Exception as e:
        logger.error(f"Fatal error starting application: {str(e)}")
        logger.error(traceback.format_exc())
        raise 