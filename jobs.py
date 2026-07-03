# jobs.py
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pydantic import BaseModel
from typing import Any, Dict, Optional

class JobStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

class Job(BaseModel):
    job_id: str
    status: JobStatus
    result: Optional[Any] = None
    error: Optional[str] = None

class JobManager:
    def __init__(self, max_workers=4):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.jobs: Dict[str, Job] = {}
        self.lock = threading.Lock()

    def submit_job(self, func, *args, **kwargs) -> str:
        job_id = str(uuid.uuid4())
        
        with self.lock:
            self.jobs[job_id] = Job(job_id=job_id, status=JobStatus.PENDING)
            
        self.executor.submit(self._run_job, job_id, func, *args, **kwargs)
        return job_id

    def _run_job(self, job_id: str, func, *args, **kwargs):
        with self.lock:
            if job_id in self.jobs:
                self.jobs[job_id].status = JobStatus.RUNNING

        try:
            result = func(*args, **kwargs)
            with self.lock:
                self.jobs[job_id].status = JobStatus.COMPLETED
                self.jobs[job_id].result = result
        except Exception as e:
            with self.lock:
                self.jobs[job_id].status = JobStatus.FAILED
                self.jobs[job_id].error = str(e)
                print(f"Job {job_id} failed: {e}")

    def get_job(self, job_id: str) -> Optional[Job]:
        with self.lock:
            return self.jobs.get(job_id)

job_manager = JobManager()
