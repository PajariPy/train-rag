"""Systems and judges selectable by name from the command line."""

from collections.abc import Callable, Sequence

from train_rag.database import get_engine
from train_rag.embedder import FineTunedGteEmbedder, GteModernBertEmbedder, MiniLmEmbedder
from train_rag.evaluation.agent import AgentSystem
from train_rag.evaluation.agent_clarify import ClarifyingSnippetAgent
from train_rag.evaluation.agent_keywords import KeywordAgentSystem
from train_rag.evaluation.agent_snippets import SnippetAgentSystem
from train_rag.evaluation.field_agent.retriever import (
    FieldAgentRetriever,
    PassageFieldAgentRetriever,
)
from train_rag.evaluation.field_agent.system import ClarifyingFieldAgent, FieldAgentSystem
from train_rag.evaluation.hybrid import PipelineRetriever
from train_rag.evaluation.judge import AnswerJudge, GeminiJudge
from train_rag.evaluation.pipeline_answer import (
    FineTunedPipelineAnswerSystem,
    PipelineAnswerSystem,
)
from train_rag.evaluation.summary_search import SummarySearchSystem
from train_rag.evaluation.system import NoAnswerSystem, OracleSystem, RagSystem
from train_rag.evaluation.usage import UsageMeter
from train_rag.gemini_client import gemini_client
from train_rag.index_bm25 import bm25_index_dir
from train_rag.models import Question
from train_rag.pipelines.retrieval import RetrievalPipeline
from train_rag.reranker import FULL_TOKENS, SHORT_TOKENS
from train_rag.retrieval import Bm25Retriever, EmbeddingRetriever, Retriever

SystemFactory = Callable[[Sequence[Question]], RagSystem]
JudgeFactory = Callable[[], AnswerJudge]
RetrieverFactory = Callable[[int | None], Retriever]

# Counts the Gemini tokens of the answers and verdicts of a run.
USAGE = UsageMeter()
# Counts the tokens of the simulated person's replies, apart from the agent's.
PERSON_USAGE = UsageMeter()

SYSTEMS: dict[str, SystemFactory] = {
    OracleSystem.name: OracleSystem,
    NoAnswerSystem.name: lambda _questions: NoAnswerSystem(),
    SummarySearchSystem.name: lambda _questions: SummarySearchSystem(
        EmbeddingRetriever(get_engine(), MiniLmEmbedder(), "summary"), gemini_client()
    ),
    PipelineAnswerSystem.name: lambda _questions: PipelineAnswerSystem(
        PipelineRetriever(RetrievalPipeline.load()), gemini_client(), USAGE
    ),
    FineTunedPipelineAnswerSystem.name: lambda _questions: FineTunedPipelineAnswerSystem(
        PipelineRetriever(RetrievalPipeline.load(embedder=FineTunedGteEmbedder())),
        gemini_client(),
        USAGE,
    ),
    AgentSystem.name: lambda _questions: AgentSystem(
        PipelineRetriever(RetrievalPipeline.load()), gemini_client(), USAGE
    ),
    SnippetAgentSystem.name: lambda _questions: SnippetAgentSystem(
        PipelineRetriever(RetrievalPipeline.load()), gemini_client(), USAGE
    ),
    KeywordAgentSystem.name: lambda _questions: KeywordAgentSystem(
        PipelineRetriever(RetrievalPipeline.load()), gemini_client(), USAGE
    ),
    ClarifyingSnippetAgent.name: lambda _questions: ClarifyingSnippetAgent(
        PipelineRetriever(RetrievalPipeline.load()), gemini_client(), USAGE
    ),
    # The accepted pipeline: general and field search, the check, the cited answer.
    FieldAgentSystem.name: lambda _questions: FieldAgentSystem.load(gemini_client(), USAGE),
    ClarifyingFieldAgent.name: lambda _questions: ClarifyingFieldAgent.load(gemini_client(), USAGE),
}
# Systems that ask the simulated person: every question needs a memory note.
CLARIFYING_SYSTEMS = {ClarifyingSnippetAgent.name, ClarifyingFieldAgent.name}
JUDGES: dict[str, JudgeFactory] = {
    GeminiJudge.name: lambda: GeminiJudge(gemini_client(), usage=USAGE),
}

# Each factory takes the sample size the index was built for (None: the whole corpus);
# only the BM25 index, kept on disk, needs it to find its folder.
RETRIEVERS: dict[str, RetrieverFactory] = {
    "minilm-summary": lambda _sample: EmbeddingRetriever(get_engine(), MiniLmEmbedder(), "summary"),
    "minilm-chunk": lambda _sample: EmbeddingRetriever(get_engine(), MiniLmEmbedder(), "chunk"),
    "gte-chunk": lambda _sample: EmbeddingRetriever(get_engine(), GteModernBertEmbedder(), "chunk"),
    "bm25": lambda sample: Bm25Retriever(bm25_index_dir(sample)),
    "hybrid": lambda sample: PipelineRetriever(
        RetrievalPipeline.load(bm25_index_dir(sample), rerank=False)
    ),
    "hybrid-rerank": lambda sample: PipelineRetriever(
        RetrievalPipeline.load(bm25_index_dir(sample), rerank=True)
    ),
    # The fine-tuned gte (exploration/embedder_finetune), searching its own `_768_ft` tables.
    "gte-ft-chunk": lambda _sample: EmbeddingRetriever(
        get_engine(), FineTunedGteEmbedder(), "chunk"
    ),
    "hybrid-ft": lambda sample: PipelineRetriever(
        RetrievalPipeline.load(
            bm25_index_dir(sample), rerank=False, embedder=FineTunedGteEmbedder()
        )
    ),
    "hybrid-ft-rerank": lambda sample: PipelineRetriever(
        RetrievalPipeline.load(
            bm25_index_dir(sample),
            rerank=True,
            embedder=FineTunedGteEmbedder(),
            rerank_tokens=FULL_TOKENS,
            reranker="cross-encoder",
        )
    ),
    # The first search until 25 Nov, without the paid rewrites: the union of both searches,
    # reranked by the cross-encoder on the first 1,024 tokens.
    "hybrid-ft-union": lambda sample: PipelineRetriever(
        RetrievalPipeline.load(
            bm25_index_dir(sample),
            embedder=FineTunedGteEmbedder(),
            union=True,
            rerank_tokens=SHORT_TOKENS,
            reranker="cross-encoder",
        )
    ),
    # The accepted first search since 25 Nov: the union of both searches' top 100,
    # reranked by LateOn (late interaction) on the first 1,024 tokens.
    "hybrid-ft-lateon": lambda sample: PipelineRetriever(
        RetrievalPipeline.load(bm25_index_dir(sample), embedder=FineTunedGteEmbedder(), union=True)
    ),
    # The accepted pipeline's agent (general + field search, the check), never asking and
    # writing no answer: its final documents, then its other candidates. Gemini, paid.
    FieldAgentRetriever.name: lambda _sample: FieldAgentRetriever.load(gemini_client(), USAGE),
    # The same agent, its result cards showing each document's passage closest to the
    # query instead of the text's start (experiment of 28 Nov). Gemini, paid.
    PassageFieldAgentRetriever.name: lambda _sample: PassageFieldAgentRetriever.load(
        gemini_client(), USAGE
    ),
}
