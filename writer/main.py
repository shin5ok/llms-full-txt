# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import json
from google.genai import types
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner

from .agent import article_flow_agent

# --- Constants ---
APP_NAME = "article_app"
USER_ID = "user_001"
SESSION_ID = "session_001"

# --- Configure Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Setup Runner and Session ---
async def setup_session_and_runner(initial_state: dict):
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID, state=initial_state)
    logger.info(f"Initial session state: {session.state}")
    runner = Runner(
        agent=article_flow_agent,
        app_name=APP_NAME,
        session_service=session_service
    )
    return session_service, runner

# --- Function to Interact with the Agent ---
async def call_agent_async(user_input_topic: str):
    """
    Sends a new topic to the agent and runs the workflow.
    """
    initial_state = {"topic": user_input_topic}
    session_service, runner = await setup_session_and_runner(initial_state)

    content = types.Content(role='user', parts=[types.Part(text=f"Generate an article about: {user_input_topic}")])
    events = runner.run_async(user_id=USER_ID, session_id=SESSION_ID, new_message=content)

    final_response = "No final response captured."
    async for event in events:
        if event.is_final_response() and event.content and event.content.parts:
            logger.info(f"Potential final response from [{event.author}]: {event.content.parts[0].text}")
            final_response = event.content.parts[0].text

    print("\n--- Agent Interaction Result ---")
    print("Agent Final Response: ", final_response)

    final_session = await session_service.get_session(app_name=APP_NAME,
                                                user_id=USER_ID,
                                                session_id=SESSION_ID)
    print("Final Session State:")
    print(json.dumps(final_session.state, indent=2, ensure_ascii=False))
    print("-------------------------------\n")

# --- Run the Agent ---
import asyncio

if __name__ == "__main__":
    # Get topic from user input
    topic = input("Enter the theme of the article: ")
    asyncio.run(call_agent_async(topic))