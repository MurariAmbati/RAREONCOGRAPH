"""
Benchmarks for RareOncoGraph.

Provides a comprehensive evaluation suite measuring the quality of analog
retrieval, drug repurposing predictions, evidence grounding, leave-one-out
transfer, and few-shot learning. Each benchmark produces standardized
:class:`BenchmarkResult` objects that feed into the reporting pipeline.

Usage::

    from rareoncograph.benchmarks import BenchmarkSuite

    suite = BenchmarkSuite()
    report = suite.run_all()
    suite.print_summary(report)
"""

from rareoncograph.benchmarks.analog_retrieval import AnalogRetrievalBenchmark
from rareoncograph.benchmarks.benchmark_suite import BenchmarkSuite
from rareoncograph.benchmarks.drug_repurposing import DrugRepurposingBenchmark
from rareoncograph.benchmarks.evidence_grounding import EvidenceGroundingBenchmark
from rareoncograph.benchmarks.few_shot_eval import FewShotEvaluationBenchmark
from rareoncograph.benchmarks.leave_one_out import LeaveOneOutBenchmark

__all__ = [
    "AnalogRetrievalBenchmark",
    "BenchmarkSuite",
    "DrugRepurposingBenchmark",
    "EvidenceGroundingBenchmark",
    "FewShotEvaluationBenchmark",
    "LeaveOneOutBenchmark",
]
