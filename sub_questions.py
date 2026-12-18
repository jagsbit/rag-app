from pydantic import BaseModel, Field
class SubQuestions(BaseModel):
    questions: list[str] = Field(
        description="Independent, self-contained questions found in the user's input"
    )