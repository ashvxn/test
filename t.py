import os 
from langchain_google_genai import GoogleGenerativeAI , ChatGoogleGenerativeAI , GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools  import tool



llm = ChatGoogleGenerativeAI(
    api_key=api,
         model = "gemini-2.5-flash"                    
                             )


embeddings = GoogleGenerativeAIEmbeddings(
    api_key=api,
    model="gemini-embedding-001"
)

texts = [" Mar Baselios College of Engineering and Technology B.Tech in Computer Science (Artificial Intelligence)" ,"""Technical  Skills • AI/ML: RAG, YOLOv5, LLaMA 3.1, MCP (Model Context Protocol), Pinecone, HuggingFace
• Languages: Python (Expert), JavaScript, Java, C, SQL
• Web/Backend: Next.js, React, Flask, Node.js, Strapi, REST APIs
• DevOps/Cloud: AWS, Docker, VPS Management (Nginx/SSL), Linux (Ubuntu/Debian), Git
• Tools: n8n, Blender (Python API), Claude API, Gemini API, Curso""" , """Professional Experience
Obsidyne
Founder & Executive Chairman
• Leading a technology firm delivering full-stack applications and AI-driven automation systems.
Sept 2025 Present
India
• Managed production-grade deployments for institutional clients including Sree Buddha College of Engineering and Sree
Narayana Healthcare Society.
• Architecting DeployDeck, a custom deployment engine reducing DevOps overhead through automated provisioning, con
tainerized workflows, and centralized VPS orchestration.
Ingmen
Backend Developer
• Developed backend services for a home services platform using Flask and SQL.
Oct 2023 Jun 2024
Remote
• Refactored legacy systems into Clean Architecture, significantly improving maintainability and scalability.
• Built real-time booking and notification systems and managed AWS-based deployments.
Radars Pvt Ltd
HR Management Intern
• Assisted in recruitment workflows, onboarding processes, and internal documentation for technical roles.
Selected AI & Systems Projects""" , """ proects  DeployDeck — Custom DevOps & Deployment Engine
Creator
Python, Docker, Nginx, AWS, Linux
2026
• Built a custom deployment engine to eliminate traditional DevOps overhead (”DevOps tax”) for rapid shipping.
• Designed a centralized VPS orchestration system enabling one-click deployments, automated SSL, reverse proxy setup,
and process management.
• Reduced deployment time from hours to minutes by abstracting infrastructure complexity into a developer-friendly inter
face.
• Implemented containerized workflows and dynamic port management for scalable multi-application hosting.
CookIS: AI-Powered Cooking Companion
Python, YOLOv5, LLaMA 3.1, Pinecone
Lead Developer
• Developed a wearable cooking assistant using smart glasses and Raspberry Pi 5.
• Built a RAG pipeline for real-time ingredient recognition and contextual step-by-step cooking guidance.
• Achieved 2 -3 second latency for full voice-to-response pipeline using optimized backend orchestration.
Architect — AI-Agentic AR Interior Design
Lead Developer
• Built an AR platform enabling real-time 3D model manipulation using natural language commands.
2025
Claude API, MCP, Unity, Python
2025
• Engineered a custom MCP system to connect LLMs with 3D engines for autonomous geometry and texture editing.
• Designed multi-agent workflows for complex scene modifications in real-world environments.
DForensic — AI Forensic Analysis Platform
Finalist
• Developed an AI-based forensic investigation system using RAG for efficient evidence analysis.
SIH 2024
• Designed optimized metadata indexing for high-speed retrieval of large-scale forensic datasets.
Institutional Web Platforms (SBCE & SN Ayurveda)
Next.js, Strapi, AWS
Full Stack Developer
• Delivered scalable institutional websites with custom CMS solutions.
• Optimized SEO, performance, and security for high-traffic academic environments.
Lytemaster.de — Scalable E-Commerce Platform
Lead Developer
• Built a high-performance product catalog supporting 5,000+ items.
• Implemented caching, pagination, and SEO-focused architecture for improved performance.
Additional Interests"""  ]


vector_db = FAISS.from_texts(texts[0] , embeddings)
for item in texts[1:]:
    vector_db.add_texts([item])

print("created vecor database")

@tool
def answer1(query: str) -> str:
    "use this tools to answers question about my resume"
    docs = vector_db.similarity_search(query , k = 1)
    return docs[0].page_content

tools = [answer1]

llm_with_tools = llm.bind_tools(tools)

query = input("ask a question about me from my resume")

answer = llm_with_tools.invoke(query)

if answer.tool_calls:
    tool_call = answer.tool_calls[0]
    print("called tool: " , tool_call['name'])

    tool_output = answer1.invoke(tool_call["args"])
    f_response = llm.invoke(f"user asked: {query} , tool response: {tool_output}")
    print(f_response.text)

else:
    print(answer)