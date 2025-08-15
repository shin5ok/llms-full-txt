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
from typing import AsyncGenerator
from typing_extensions import override

from google.adk.agents import LlmAgent, BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.tools import google_search

# --- Constants ---
GEMINI_MODEL = "gemini-2.5-flash"

# --- Configure Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --- Custom Orchestrator Agent ---
class ArticleFlowAgent(BaseAgent):
    """
    Custom agent for an article generation and refinement workflow.
    """

    research_agent: LlmAgent
    writer_agent: LlmAgent
    reviewer_agent: LlmAgent

    model_config = {"arbitrary_types_allowed": True}

    def __init__(
        self,
        name: str,
        research_agent: LlmAgent,
        writer_agent: LlmAgent,
        reviewer_agent: LlmAgent,
    ):
        sub_agents_list = [
            research_agent,
            writer_agent,
            reviewer_agent,
        ]
        super().__init__(
            name=name,
            research_agent=research_agent,
            writer_agent=writer_agent,
            reviewer_agent=reviewer_agent,
            sub_agents=sub_agents_list,
        )

    @override
    async def _run_async_impl(
        self,
        ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        """
        Implements the custom orchestration logic for the article workflow.
        """
        logger.info(f"[{self.name}] Starting article generation workflow.")

        # 1. Research
        logger.info(f"[{self.name}] Running ResearchAgent...")
        async for event in self.research_agent.run_async(ctx):
            yield event

        if "research_report" not in ctx.session.state or not ctx.session.state["research_report"]:
             logger.error(f"[{self.name}] Failed to generate research report. Aborting workflow.")
             return

        # 2. Write Article
        logger.info(f"[{self.name}] Running WriterAgent...")
        async for event in self.writer_agent.run_async(ctx):
            yield event

        if "article" not in ctx.session.state or not ctx.session.state["article"]:
             logger.error(f"[{self.name}] Failed to write article. Aborting workflow.")
             return

        # 3. Review Article
        logger.info(f"[{self.name}] Running ReviewerAgent...")
        async for event in self.reviewer_agent.run_async(ctx):
            yield event

        logger.info(f"[{self.name}] Workflow finished.")


# --- Define the individual LLM agents ---
research_agent = LlmAgent(
    name="ResearchAgent",
    model=GEMINI_MODEL,
    instruction="""You are a research assistant. Based on the 'topic' in the session state,
use the google_search tool to gather information and create a concise research report.
The report should summarize key points and findings.""",
    tools=[google_search],
    output_key="research_report",
)

writer_agent = LlmAgent(
    name="WriterAgent",
    model=GEMINI_MODEL,
    instruction="""You are a content writer. Using the 'research_report' from the session state,
write a well-structured and engaging article.
The article should be clear, informative, and easy to read.""",
    output_key="article",
)

reviewer_agent = LlmAgent(
    name="ReviewerAgent",
    model=GEMINI_MODEL,
    instruction="""You are a review editor. Review the 'article' in the session state.
Check for the following:
- Clarity and readability
- Factual accuracy based on the research report
- Adherence to a neutral and objective tone.
If the article is good, respond with 'OK'.
If there are issues, provide a bulleted list of specific points for revision.""",
    output_key="review_feedback",
)

# --- Create the custom agent instance ---
article_flow_agent = ArticleFlowAgent(
    name="ArticleFlowAgent",
    research_agent=research_agent,
    writer_agent=writer_agent,
    reviewer_agent=reviewer_agent,
)
