"""Pipeline monitoring and metrics."""

from datetime import datetime
from typing import Any
from collections import defaultdict


class PipelineMonitor:
    """Monitor pipeline executions and collect metrics."""

    def __init__(self):
        self._runs: dict[str, dict] = {}
        self._metrics: dict[str, list] = defaultdict(list)

    def start_run(self, run_id: str, pipeline_name: str) -> None:
        """Record start of a pipeline run."""
        self._runs[run_id] = {
            "pipeline_name": pipeline_name,
            "started_at": datetime.now(),
            "status": "running",
            "stages": [],
            "current_stage": None,
        }

    def start_stage(self, run_id: str, stage_name: str) -> None:
        """Record start of a stage."""
        if run_id in self._runs:
            self._runs[run_id]["current_stage"] = {
                "name": stage_name,
                "started_at": datetime.now(),
            }

    def end_stage(
        self,
        run_id: str,
        rows_processed: int = 0,
        metadata: dict | None = None,
    ) -> None:
        """Record end of a stage."""
        if run_id in self._runs and self._runs[run_id]["current_stage"]:
            stage = self._runs[run_id]["current_stage"]
            stage["ended_at"] = datetime.now()
            stage["duration_seconds"] = (stage["ended_at"] - stage["started_at"]).total_seconds()
            stage["rows_processed"] = rows_processed
            stage["metadata"] = metadata or {}
            self._runs[run_id]["stages"].append(stage)
            self._runs[run_id]["current_stage"] = None

    def end_run(
        self,
        run_id: str,
        status: str,
        total_rows: int = 0,
        error: str | None = None,
    ) -> None:
        """Record end of a pipeline run."""
        if run_id in self._runs:
            run = self._runs[run_id]
            run["ended_at"] = datetime.now()
            run["duration_seconds"] = (run["ended_at"] - run["started_at"]).total_seconds()
            run["status"] = status
            run["total_rows"] = total_rows
            run["error"] = error

            # Record metrics
            self._metrics[run["pipeline_name"]].append({
                "run_id": run_id,
                "duration": run["duration_seconds"],
                "rows": total_rows,
                "status": status,
                "timestamp": run["ended_at"],
            })

    def get_run_status(self, run_id: str) -> dict | None:
        """Get status of a specific run."""
        return self._runs.get(run_id)

    def get_pipeline_stats(self, pipeline_name: str) -> dict[str, Any]:
        """Get statistics for a pipeline."""
        runs = self._metrics.get(pipeline_name, [])
        if not runs:
            return {"total_runs": 0}

        successful = [r for r in runs if r["status"] == "completed"]
        failed = [r for r in runs if r["status"] == "failed"]

        stats = {
            "total_runs": len(runs),
            "successful_runs": len(successful),
            "failed_runs": len(failed),
            "success_rate": round(len(successful) / len(runs) * 100, 2),
        }

        if successful:
            durations = [r["duration"] for r in successful]
            rows = [r["rows"] for r in successful]
            stats["avg_duration_seconds"] = round(sum(durations) / len(durations), 2)
            stats["avg_rows_processed"] = round(sum(rows) / len(rows), 0)
            stats["total_rows_processed"] = sum(rows)

        return stats

    def get_recent_runs(self, limit: int = 10) -> list[dict]:
        """Get most recent runs across all pipelines."""
        all_runs = []
        for run_id, run_data in self._runs.items():
            all_runs.append({
                "run_id": run_id,
                **run_data,
            })

        return sorted(
            all_runs,
            key=lambda x: x.get("started_at", datetime.min),
            reverse=True,
        )[:limit]

    def get_health_summary(self) -> dict[str, Any]:
        """Get overall health summary."""
        all_runs = list(self._runs.values())
        if not all_runs:
            return {"status": "no_data", "message": "No pipeline runs recorded"}

        recent_runs = [r for r in all_runs if r.get("ended_at")][-20:]

        if not recent_runs:
            return {"status": "unknown", "message": "No completed runs"}

        failed = sum(1 for r in recent_runs if r.get("status") == "failed")
        success_rate = (len(recent_runs) - failed) / len(recent_runs) * 100

        if success_rate >= 95:
            status = "healthy"
        elif success_rate >= 80:
            status = "warning"
        else:
            status = "critical"

        return {
            "status": status,
            "recent_success_rate": round(success_rate, 2),
            "recent_runs_checked": len(recent_runs),
            "recent_failures": failed,
        }
