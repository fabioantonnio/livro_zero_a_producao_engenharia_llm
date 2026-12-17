"""
CrewAI: Role-based multi-agent crews
pip install crewai
"""

from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ---------------------------------------------------------
# DEFINIR AGENTES COM ROLES
# ---------------------------------------------------------
from crewai.tools import tool as crewai_tool


@crewai_tool
def search_tool(query: str) -> str:
    """Busca informações na web sobre um tópico."""
    # Implementar busca real (Serper, Bing, etc.)
    return f"Search results for: {query}"


researcher = Agent(
    role="Senior Researcher",
    goal="Find comprehensive information about {topic}",
    backstory="You're an expert researcher with 20 years experience in technical research.",
    verbose=True,
    llm=llm,
    tools=[search_tool],  # tools customizados
    allow_delegation=False,
)

writer = Agent(
    role="Technical Writer",
    goal="Write a clear, accurate technical report on {topic}",
    backstory="You're a skilled technical writer who makes complex topics accessible.",
    verbose=True,
    llm=llm,
    allow_delegation=False,
)

reviewer = Agent(
    role="Quality Reviewer",
    goal="Review the report for accuracy, clarity, and completeness",
    backstory="You're a meticulous editor with high standards.",
    verbose=True,
    llm=llm,
    allow_delegation=False,
)

# ---------------------------------------------------------
# DEFINIR TASKS
# ---------------------------------------------------------
research_task = Task(
    description="Research {topic} thoroughly. Find latest developments, key papers, applications.",
    expected_output="Comprehensive research notes with sources",
    agent=researcher,
)

write_task = Task(
    description="Write a technical report based on research. Include intro, methods, results, conclusion.",
    expected_output="Well-structured technical report (2000+ words)",
    agent=writer,
    context=[research_task],  # Depende de research_task
)

review_task = Task(
    description="Review the report for technical accuracy, clarity, citations.",
    expected_output="Review report with suggested improvements",
    agent=reviewer,
    context=[write_task],
)

# ---------------------------------------------------------
# CREW E EXECUÇÃO
# ---------------------------------------------------------
crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, write_task, review_task],
    process=Process.sequential,  # ou Process.hierarchical
    verbose=2,
)

result = crew.kickoff(inputs={"topic": "Transformer architectures in 2024"})
print(result)
