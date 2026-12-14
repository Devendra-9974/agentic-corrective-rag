import operator
from typing import Annotated, List, TypedDict, Literal
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


# 1. Define Graph State
class GraphState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    question: str
    search_query: str
    documents: List[Document]
    retry_count: int
    trace: Annotated[List[str], operator.add]


# 2. Structured Output Schema for Document Grader
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: Literal["yes", "no"] = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


def build_rag_graph(retriever):
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
    structured_grader = llm.with_structured_output(GradeDocuments)

    # --- NODE 1: Contextualize Follow-up Question ---
    def contextualize_node(state: GraphState):
        question = state["question"]
        history = state.get("messages", [])[:-1]  # Exclude current message

        if not history:
            return {
                "search_query": question,
                "retry_count": 0,
                "trace": ["contextualize (standalone)"]
            }

        prompt = ChatPromptTemplate.from_messages([
            ("system", "Rewrite the latest user question into a standalone search query using the chat history. Do NOT answer it."),
            ("placeholder", "{history}"),
            ("human", "{question}")
        ])
        chain = prompt | llm | StrOutputParser()
        standalone = chain.invoke({"history": history[-4:], "question": question})
        return {
            "search_query": standalone,
            "retry_count": 0,
            "trace": [f"contextualize -> '{standalone}'"]
        }

    # --- NODE 2: Retrieve Documents ---
    def retrieve_node(state: GraphState):
        query = state["search_query"]
        docs = retriever.invoke(query)
        return {
            "documents": docs,
            "trace": [f"retrieve ({len(docs)} chunks)"]
        }

    # --- NODE 3: Grade Retrieved Documents ---
    def grade_documents_node(state: GraphState):
        question = state["search_query"]
        docs = state["documents"]

        grade_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a strict relevance grader. Assess whether the retrieved document chunk contains keywords or semantic meaning that helps answer the user question. Answer 'yes' or 'no'."),
            ("human", "Retrieved document:\n\n{document}\n\nUser question: {question}")
        ])
        grader_chain = grade_prompt | structured_grader

        filtered_docs = []
        for doc in docs:
            score = grader_chain.invoke({"question": question, "document": doc.page_content})
            if score.binary_score == "yes":
                filtered_docs.append(doc)

        return {
            "documents": filtered_docs,
            "trace": [f"grade ({len(filtered_docs)}/{len(docs)} passed)"]
        }

    # --- NODE 4: Transform / Rewrite Query on Failure ---
    def transform_query_node(state: GraphState):
        query = state["search_query"]
        retries = state.get("retry_count", 0) + 1

        rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a search query optimizer. The previous search query failed to retrieve relevant PDF chunks. Rewrite it using synonyms, broader terms, or key concepts to improve vector retrieval. Output ONLY the rewritten query."),
            ("human", "Failed query: {query}")
        ])
        chain = rewrite_prompt | llm | StrOutputParser()
        better_query = chain.invoke({"query": query})

        return {
            "search_query": better_query,
            "retry_count": retries,
            "trace": [f"rewrite (attempt {retries}) -> '{better_query}'"]
        }

    # --- NODE 5: Generate Cited Answer ---
    def generate_node(state: GraphState):
        question = state["question"]
        docs = state["documents"]

        formatted_context = "\n\n".join(
            f"[Source: {d.metadata.get('source_name', 'PDF')}, Page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
            for d in docs
        )

        gen_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a precise research assistant. Answer the user's question using ONLY the verified context below. "
             "Cite sources inline like [Source Name, Page X] after key claims. Do not use outside knowledge.\n\n"
             "Context:\n{context}"),
            ("human", "{question}")
        ])
        chain = gen_prompt | llm | StrOutputParser()
        answer = chain.invoke({"context": formatted_context, "question": question})

        return {
            "messages": [AIMessage(content=answer)],
            "trace": ["generate (success)"]
        }

    # --- NODE 6: Fallback Refusal ---
    def fallback_node(state: GraphState):
        msg = "I searched the uploaded documents and refined the query, but could not find verified information to answer that question."
        return {
            "messages": [AIMessage(content=msg)],
            "trace": ["fallback (no relevant context)"]
        }

    # --- CONDITIONAL EDGE ROUTER ---
    def decide_next_step(state: GraphState) -> Literal["generate", "transform_query", "fallback"]:
        if len(state["documents"]) > 0:
            return "generate"
        if state.get("retry_count", 0) < 2:
            return "transform_query"
        return "fallback"

    # --- ASSEMBLE GRAPH ---
    workflow = StateGraph(GraphState)

    workflow.add_node("contextualize", contextualize_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("transform_query", transform_query_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("fallback", fallback_node)

    workflow.add_edge(START, "contextualize")
    workflow.add_edge("contextualize", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        decide_next_step,
        {
            "generate": "generate",
            "transform_query": "transform_query",
            "fallback": "fallback"
        }
    )
    workflow.add_edge("transform_query", "retrieve")  # Cyclic self-correction loop
    workflow.add_edge("generate", END)
    workflow.add_edge("fallback", END)

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)