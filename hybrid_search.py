from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from sub_questions import SubQuestions
import re
from rank_bm25 import BM25Okapi


load_dotenv()

TOP_K = 4
MAX_DISTANCE = 1.5   # lower distance = more similar; chunks above this are dropped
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

# ---------- prepare the keyword index ----------

# Get all chunk texts stored in Chroma. This returns a dictionary,
# and data["documents"] is a list of strings (one per chunk).
data = vectorstore.get(include=["documents"])
texts = data["documents"]
def tokenize(text):
    """Convert text to a list of lowercase words."""
    text = text.lower()
    words = re.findall(r"\w+", text)   # finds all words (letters/digits), ignores punctuation
    return words


# BM25 needs each chunk as a list of words
tokenized_chunks = []
for text in texts:
    tokenized_chunks.append(tokenize(text))

bm25 = BM25Okapi(tokenized_chunks)
# ---------- keyword search ----------

def keyword_search(query, k=4):
    """Return the top k chunk texts that best match the query words."""
    query_words = tokenize(query)
    scores = bm25.get_scores(query_words)   # one score per chunk, same order as texts

    # Build a list of (score, index) pairs, skipping chunks with score 0
    scored_chunks = []
    for index in range(len(texts)):
        if scores[index] > 0:
            scored_chunks.append((scores[index], index))

    # Tuples sort by their first item (the score). Highest first.
    scored_chunks.sort(reverse=True)

    # Take the top k and collect their texts
    result = []
    for i in range(len(scored_chunks)):
        if i >= k:
            break
        chunk_index = scored_chunks[i][1]
        result.append(texts[chunk_index])
    return result

# ---------- Reciprocal Rank Fusion ----------

def rrf(result_lists, k=60):
    """
    result_lists: a list of ranked lists, e.g. [keyword_results, semantic_results]
    Returns one combined list of chunk texts, best first.
    """
    scores = {}   # dictionary: chunk text -> total RRF score

    for results in result_lists:
        rank = 1
        for text in results:
            points = 1 / (k + rank)

            if text in scores:
                scores[text] = scores[text] + points
            else:
                scores[text] = points

            rank = rank + 1

    # Turn the dictionary into a list of (score, text) pairs
    scored_texts = []
    for text in scores:
        scored_texts.append((scores[text], text))

    # Sort by score, highest first
    scored_texts.sort(reverse=True)

    # Keep only the texts, in sorted order
    sorted_texts = []
    for pair in scored_texts:
        sorted_texts.append(pair[1])
    return sorted_texts


def search_one(sub_question):
    """Hybrid search (semantic + keyword) for ONE sub-question."""

    # 1. Semantic search, keeping only chunks that are close enough
    results = vectorstore.similarity_search_with_score(sub_question, k=10)

    semantic_texts = []
    for doc, distance in results:
        if distance < MAX_DISTANCE:
            semantic_texts.append(doc.page_content)

    # If nothing is close in meaning, treat this question as "not found"
    if len(semantic_texts) == 0:
        return {"question": sub_question, "docs": []}

    # 2. Keyword search (fast, local, no network)
    keyword_texts = keyword_search(sub_question, k=10)

    # 3. Combine both ranked lists with Reciprocal Rank Fusion
    fused = rrf([keyword_texts, semantic_texts])

    # 4. Keep only the top few chunks
    top_chunks = fused[:TOP_K]
    return {"question": sub_question, "docs": top_chunks}


def retrieve_for_all(user_input):
    sub_questions = decomposer.invoke({"input": user_input}).questions
    if len(sub_questions) == 0:
        sub_questions = [user_input]
    print("Sub-questions:", sub_questions)

    # Run search_one for every sub-question in parallel
    with ThreadPoolExecutor(max_workers=len(sub_questions)) as pool:
        results = list(pool.map(search_one, sub_questions))

    # Split into answerable / not answerable
    answerable = []
    not_found = []
    for r in results:
        if len(r["docs"]) > 0:
            answerable.append(r)
        else:
            not_found.append(r["question"])

    return answerable, not_found


user_input = input("Ask: ")
answerable, not_found = retrieve_for_all(user_input)

if not answerable:
    print("\nNo relevant context found for any question. Cannot answer.")
    exit()

# Build context grouped per sub-question
context_blocks = []
for r in answerable:
    chunks_text = "\n\n".join(r["docs"])    # r["docs"] is already a list of strings
    block = "### Context for: " + r["question"] + "\n" + chunks_text
    context_blocks.append(block)
context = "\n\n".join(context_blocks)

# Only the answerable questions are sent to the LLM
question_lines = []
number = 1
for r in answerable:
    question_lines.append(str(number) + ". " + r["question"])
    number = number + 1
questions_text = "\n".join(question_lines)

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