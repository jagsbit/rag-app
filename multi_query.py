from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from sub_questions import SubQuestions

load_dotenv()

TOP_K = 4
MAX_DISTANCE = 1.2   # lower distance = more similar; chunks above this are dropped
SHOW_SCORES = False   # put this near TOP_K and MAX_DISTANCE

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

decompose_prompt = ChatPromptTemplate.from_template(
    """Split the user input into separate, self-contained questions.
If it contains only one question, return just that one.

Input: {input}"""
)

answer_prompt = ChatPromptTemplate.from_template(
    """Answer each question below using ONLY its own context.
If a question's answer is not in its context, say "I don't know" for that question.

{context}

Questions to answer:
{questions}"""
)

decomposer = decompose_prompt | llm.with_structured_output(SubQuestions)


def search_one(sub_question):
    """Search for ONE sub-question and return only the close-enough chunks."""
    results = vectorstore.similarity_search_with_score(sub_question, k=TOP_K)

    if SHOW_SCORES:
        print(f"\nResults for: {sub_question}")
        for doc, distance in results:
            page = doc.metadata.get("page_label", "?")
            print(f"  distance={distance:.3f} | page {page}")

    good_docs = [doc for doc, distance in results if distance < MAX_DISTANCE]
    return {"question": sub_question, "docs": good_docs}

def retrieve_for_all(user_input):
    sub_questions = decomposer.invoke({"input": user_input}).questions
    if not sub_questions:
        sub_questions = [user_input]
    print("Sub-questions:", sub_questions)

    # Run all searches in parallel
    with ThreadPoolExecutor(max_workers=len(sub_questions)) as pool:
        results = list(pool.map(search_one, sub_questions))

    # Split into answerable / not answerable, decided by code
    answerable = [r for r in results if r["docs"]]
    not_found = [r["question"] for r in results if not r["docs"]]
    return answerable, not_found


user_input = input("Ask: ")
answerable, not_found = retrieve_for_all(user_input)

if not answerable:
    print("\nNo relevant context found for any question. Cannot answer.")
    exit()

# Build context grouped per sub-question
context_blocks = []
for r in answerable:
    chunks = "\n\n".join(doc.page_content for doc in r["docs"])
    # print("Printing question for context block:")
    # print(r["question"])
    context_blocks.append(f"### Context for: {r['question']}\n{chunks}")
context = "\n\n".join(context_blocks)

# Only the answerable questions are sent to the LLM
questions_text = "\n".join(f"{i}. {r['question']}" for i, r in enumerate(answerable, 1))

filled_prompt = answer_prompt.invoke({"context": context, "questions": questions_text})

print("\nAnswer:")
for chunk in llm.stream(filled_prompt):
    print(chunk.content, end="", flush=True)
print()

# Code reports the unanswerable ones, no LLM guessing
if not_found:
    print("\nNot found in the document:")
    for q in not_found:
        print(f"  - {q}")