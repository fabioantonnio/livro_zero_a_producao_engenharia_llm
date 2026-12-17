"""
Docker Sandbox para execucao segura de codigo
"""

import docker
import tempfile
import os
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
from contextlib import contextmanager


@dataclass
class SandboxConfig:
    image: str = "python:3.11-slim"
    memory_limit: str = "512m"
    cpu_limit: float = 1.0
    network_disabled: bool = True
    read_only_fs: bool = True
    tmpfs_size: str = "100m"
    user: str = "nobody"
    working_dir: str = "/workspace"
    timeout: int = 30


class DockerSandbox:
    def __init__(self, config: SandboxConfig = None):
        self.config = config or SandboxConfig()
        self.client = docker.from_env()
        self._ensure_image()

    def _ensure_image(self):
        try:
            self.client.images.get(self.config.image)
        except docker.errors.ImageNotFound:
            print(f"Pulling image {self.config.image}...")
            self.client.images.pull(self.config.image)

    @contextmanager
    def container(self, files: Dict[str, str] = None):
        """Context manager para container temporario"""
        with tempfile.TemporaryDirectory() as tmpdir:
            if files:
                for filename, content in files.items():
                    filepath = os.path.join(tmpdir, filename)
                    os.makedirs(os.path.dirname(filepath), exist_ok=True)
                    with open(filepath, 'w') as f:
                        f.write(content)

            volumes = {tmpdir: {'bind': self.config.working_dir, 'mode': 'rw'}}

            container = self.client.containers.run(
                self.config.image,
                command="sleep infinity",
                detach=True,
                volumes=volumes,
                working_dir=self.config.working_dir,
                mem_limit=self.config.memory_limit,
                cpu_quota=int(self.config.cpu_limit * 100000),
                network_disabled=self.config.network_disabled,
                read_only=self.config.read_only_fs,
                tmpfs={"/tmp": f"size={self.config.tmpfs_size}"} if self.config.tmpfs_size else None,
                user=self.config.user,
                security_opt=["no-new-privileges:true"],
                cap_drop=["ALL"],
            )

            try:
                yield container
            finally:
                container.stop(timeout=5)
                container.remove()

    def execute(self, code: str, files: Dict[str, str] = None,
                command: str = None, timeout: int = None) -> Dict:
        """Executa codigo no sandbox"""
        timeout = timeout or self.config.timeout

        all_files = files or {}
        if not command:
            all_files["main.py"] = code
            command = "python main.py"

        with self.container(files=all_files) as container:
            try:
                exec_result = container.exec_run(
                    command,
                    workdir=self.config.working_dir,
                    timeout=30,
                    demux=True,
                )

                stdout, stderr = exec_result.output
                exit_code = exec_result.exit_code

                return {
                    "success": exit_code == 0,
                    "exit_code": exit_code,
                    "stdout": stdout.decode() if stdout else "",
                    "stderr": stderr.decode() if stderr else "",
                    "execution_time": 0,
                }
            except Exception as e:
                return {
                    "success": False,
                    "error": str(e),
                    "exit_code": -1,
                    "stdout": "",
                    "stderr": str(e),
                }

    def run_python(self, code: str, packages: List[str] = None) -> Dict:
        """Executa Python com pacotes opcionais"""
        if packages:
            install_code = f"""
import subprocess
import sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet"] + {packages})
"""
            code = install_code + "\n" + code

        return self.execute(code, command="python -c \"$(cat)\"", files={"script.py": code})
