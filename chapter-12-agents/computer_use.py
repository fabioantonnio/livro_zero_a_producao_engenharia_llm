"""
Computer Use: Agentes que controlam GUI/OS (OSWorld, WebShop, etc.)
"""

from typing import Dict, List, Tuple, Callable
from dataclasses import dataclass
from abc import ABC, abstractmethod
import base64
import pyautogui
import subprocess
import json


@dataclass
class Observation:
    screenshot: bytes  # base64 encoded
    timestamp: float
    metadata: Dict


@dataclass
class Action:
    type: str  # click, double_click, type, scroll, key, drag, wait
    x: int = None
    y: int = None
    text: str = None
    key: str = None
    direction: str = None  # up, down, left, right
    duration: float = 1.0


class Environment(ABC):
    @abstractmethod
    def reset(self) -> Observation:
        pass

    @abstractmethod
    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict]:
        pass

    @abstractmethod
    def close(self):
        pass


class DesktopEnvironment(Environment):
    """Ambiente desktop real (pyautogui)"""
    def __init__(self, width: int = 1920, height: int = 1080):
        self.width = width
        self.height = height
        # ⚠️ FAILSAFE move o mouse para canto superior esquerdo para abortar emergencialmente
        pyautogui.FAILSAFE = True
        # ⚠️ PAUSE adiciona delay entre ações (reduz velocidade mas evita erros)
        pyautogui.PAUSE = 0.1

    def reset(self) -> Observation:
        screenshot = pyautogui.screenshot()
        return Observation(
            screenshot=self._encode_image(screenshot),
            timestamp=0,
            metadata={'width': self.width, 'height': self.height}
        )

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict]:
        reward = 0.0
        done = False

        if action.type == "click":
            pyautogui.click(action.x, action.y)
        elif action.type == "double_click":
            pyautogui.doubleClick(action.x, action.y)
        elif action.type == "type":
            pyautogui.write(action.text, interval=0.05)
        elif action.type == "key":
            pyautogui.press(action.key)
        elif action.type == "scroll":
            pyautogui.scroll(action.direction == "up" and 100 or -100)
        elif action.type == "drag":
            pyautogui.dragTo(action.x, action.y, duration=action.duration)
        elif action.type == "wait":
            import time
            time.sleep(action.duration)

        # Nova observação
        screenshot = pyautogui.screenshot()
        obs = Observation(
            screenshot=self._encode_image(screenshot),
            timestamp=0,
            metadata={}
        )

        return obs, reward, done, {}

    def _encode_image(self, img) -> bytes:
        import io
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        return base64.b64encode(buf.getvalue()).decode()


class ComputerUseAgent:
    def __init__(self, vlm_generate: Callable, policy_generate: Callable, env: Environment):
        """
        vlm_generate: Callable(prompt: str, image: bytes) -> str
            Função que recebe prompt de texto e imagem (base64 ou bytes) e retorna descrição.
        policy_generate: Callable(prompt: str, temperature: float) -> str
            Função que recebe prompt de texto e retorna ação em JSON.
        """
        self.vlm = vlm_generate
        self.policy = policy_generate
        self.env = env
        self.max_steps = 50

    def run(self, instruction: str) -> Dict:
        obs = self.env.reset()
        trajectory = []

        for step in range(self.max_steps):
            # VLM entende screenshot + instrução
            vlm_prompt = f"""Instruction: {instruction}
Current screenshot: [image]
What do you see? What's the current state?"""

            understanding = self.vlm(vlm_prompt, obs.screenshot)

            # Policy decide próxima ação
            policy_prompt = f"""Instruction: {instruction}
Understanding: {understanding}
Available actions: click(x,y), double_click(x,y), type(text), key(key), scroll(direction), wait(seconds)

Next action (JSON):"""

            action_json = self.policy(policy_prompt)

            try:
                action_dict = json.loads(action_json)
                action = Action(**action_dict)
            except:
                action = Action(type="wait", duration=1.0)

            # Execute
            obs, reward, done, info = self.env.step(action)

            trajectory.append({
                'step': len(trajectory),
                'understanding': understanding,
                'action': action.__dict__,
                'reward': reward,
            })

            if done:
                break

        return {'trajectory': trajectory, 'success': done}
