import typer
from typing import Optional, List
from phi.agent import Agent                                      # ← ADD THIS
from phi.storage.agent.postgres import PgAgentStorage           # ← keep only this
from phi.knowledge.pdf import PDFUrlKnowledgeBase
from phi.vectordb.pgvector import PgVector2
from phi.model.groq import Groq                                  # ← ADD THIS

import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

db_url = "postgresql+psycopg://ai:ai@localhost:5532/ai"


knowledge_base = PDFUrlKnowledgeBase(
    urls=["https://phi-public.s3.amazonaws.com/recipes/ThaiRecipes.pdf"],
    vector_db=PgVector2(collection="recipes", db_url=db_url,),
)

knowledge_base.load()

storage = PgAgentStorage(table_name="pdf_agent", db_url=db_url)

def pdf_agent(new: bool = False, user: str = "user"):
    session_id: Optional[str] = None

    if not new:
        existing_sessions: List[str] = storage.get_all_session_ids(user)
        if len(existing_sessions) > 0:
            session_id = existing_sessions[0]

    agent = Agent(
        model=Groq(id="llama-3.3-70b-versatile"),                        # ← ADD THIS
        session_id=session_id,
        user_id=user,
        knowledge=knowledge_base,
        storage=storage,
        show_tool_calls=True,
        read_chat_history=True,
    )

    if session_id is None:
        session_id = agent.session_id
        print(f"Started Session: {session_id}\n")
    else:
        print(f"Continuing Session: {session_id}\n")

    agent.cli_app(markdown=True)


if __name__ == "__main__":
    typer.run(pdf_agent)