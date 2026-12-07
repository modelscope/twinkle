# Copyright (c) ModelScope Contributors. All rights reserved.
import re
from typing import Any, Dict, List, Optional

from twinkle.data_format import Message, Trajectory
from .base import Preprocessor


class OlympiadBenchProcessor(Preprocessor):
    """Preprocessor for OlympiadBench (multimodal math/physics problems).

    Row fields: question, solution, final_answer (sequence), context, image_1..image_9,
    subject ('maths'/'physics'), is_multiple_answer, unit. Ground truth is stored in
    user_data for reward computation.
    """
    system_prompt_zh = ('你是一个专业的数学和物理解题助手。请仔细分析题目，'
                        '逐步推理解答，并将最终答案用 \\boxed{} 格式给出。'
                        '如果有多个答案，请用逗号分隔。')

    system_prompt_en = ('You are a professional math and physics problem solver. '
                        'Analyze the problem carefully, solve it step by step, '
                        'and provide your final answer in \\boxed{} format. '
                        'If there are multiple answers, separate them with commas.')

    def __init__(self, system: Optional[str] = None, language: str = 'zh'):
        """Initialize the preprocessor.

        Args:
            system: Custom system prompt; None uses the default for ``language``.
            language: 'zh' (default) or 'en'.
        """
        self.language = language
        if system is not None:
            self.system = system
        else:
            self.system = self.system_prompt_zh if language == 'zh' else self.system_prompt_en

    def _collect_images(self, row: Dict[str, Any]) -> List[Any]:
        """Collect all non-null images from row; kept as-is (PIL/bytes) since preprocessing is lazy."""
        images = []
        for i in range(1, 10):
            img = row.get(f'image_{i}')
            if img is not None:
                images.append(img)
        return images

    def _format_final_answer(self, final_answer: Any, unit: str = '') -> str:
        """Format final answer(s) as a string for comparison.

        Unit is intentionally NOT appended (it would cause spurious mismatches); it is
        preserved in user_data for optional downstream use.
        """
        if isinstance(final_answer, list):
            answers = [str(a).strip() for a in final_answer if a]
            answer_str = ', '.join(answers)
        else:
            answer_str = str(final_answer).strip() if final_answer else ''
        return answer_str

    def __call__(self, rows: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        rows = self.map_col_to_row(rows)
        rows = [self.preprocess(row) for row in rows]
        rows = self.map_row_to_col(rows)
        return rows

    def preprocess(self, row: Dict[str, Any]) -> Trajectory:
        question = row.get('question', '')
        context = row.get('context', '')
        final_answer = row.get('final_answer', [])
        unit = row.get('unit', '')

        # Collect images
        images = self._collect_images(row)

        # Build question content with image placeholders
        content_parts = []

        # Add images directly in blocks
        for img in images:
            content_parts.append({'type': 'image', 'url': img})

        # Add context if exists
        if context:
            content_parts.append({'type': 'text', 'text': f'背景信息：{context}\n\n'})

        # Add question
        content_parts.append({'type': 'text', 'text': question})

        # Create user message with multimodal content
        if images:
            user_message = Message(
                role='user',
                content=content_parts,
            )
        else:
            # No images, use plain text
            full_text = f'背景信息：{context}\n\n{question}' if context else question
            user_message = Message(role='user', content=full_text)

        messages = [
            Message(role='system', content=self.system),
            user_message,
        ]

        # Format ground truth
        ground_truth = self._format_final_answer(final_answer, unit)

        return Trajectory(
            messages=messages,
            user_data=[
                ('ground_truth', ground_truth),
                # The reward's multi-answer branch keys off this flag.
                ('is_multiple_answer', bool(row.get('is_multiple_answer'))),
            ],
        )
