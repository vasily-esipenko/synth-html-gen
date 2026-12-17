import shutil
import subprocess
import tempfile
import uuid
from contextlib import suppress
from pathlib import Path

from PIL import Image


def run_custom(
    image: Image.Image, code: str, seed: int, config: dict
) -> Image.Image:
    if not config.get("allow_custom", False):
        raise ValueError("Custom augmentation scripts are disabled")
    if not isinstance(code, str) or len(code) > 20000:
        raise ValueError(
            "Custom script must be a string of at most 20000 characters"
        )
    if not shutil.which("docker"):
        raise ValueError("Install Docker to run custom effects")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        inputs, outputs = root / "input", root / "output"
        inputs.mkdir()
        outputs.mkdir()
        outputs.chmod(0o777)
        image.save(inputs / "page.png")
        (inputs / "effect.py").write_text(code)
        (inputs / "run.py").write_text(
            "import random\nimport numpy as np\nfrom PIL import Image\n"
            "from effect import augment\n"
            f"random.seed({seed}); np.random.seed({seed})\n"
            "image = Image.open('/input/page.png').convert('RGB')\n"
            f"result = augment(image, np.random.default_rng({seed}))\n"
            "assert isinstance(result, Image.Image)\n"
            "assert result.size == image.size\n"
            "result.convert('RGB').save('/output/page.png')\n"
        )
        name = "synth-effect-" + uuid.uuid4().hex
        try:
            result = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--pull=never",
                    "--name",
                    name,
                    "--network=none",
                    "--read-only",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--pids-limit=64",
                    "--memory=512m",
                    "--cpus=1",
                    "--user=65534:65534",
                    "--tmpfs=/tmp:rw,noexec,nosuid,size=32m",
                    "--mount",
                    f"type=bind,src={inputs},dst=/input,readonly",
                    "--mount",
                    f"type=bind,src={outputs},dst=/output",
                    config.get("docker_image", "synth-effects:local"),
                    "python",
                    "-B",
                    "/input/run.py",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=config.get("script_timeout", 30),
            )
            if result.returncode:
                raise ValueError(
                    f"Custom effect exited with code {result.returncode}: "
                    + result.stderr[-2000:]
                )
            destination = outputs / "page.png"
            if destination.is_symlink():
                raise ValueError("Custom effect output must be a regular PNG")
            with Image.open(destination) as output:
                if output.size != image.size or output.format != "PNG":
                    raise ValueError(
                        "Custom effect changed page dimensions or format"
                    )
                return output.convert("RGB")
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ValueError(f"Custom effect failed: {error}") from error
        finally:
            with suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(
                    ["docker", "rm", "-f", name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
