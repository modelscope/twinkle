# Copyright (c) ModelScope Contributors. All rights reserved.
"""TransformersModel.save() against a mock S3 (moto): a rank-local failure during a re-save."""
import os
import shutil
import tempfile
import unittest
from unittest import mock

try:
    import s3fs
    from moto.server import ThreadedMotoServer
except ImportError:  # pragma: no cover
    s3fs = None


@unittest.skipIf(s3fs is None, 'requires s3fs and moto[server]')
class TestTransformersRemoteSave(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadedMotoServer(ip_address='127.0.0.1', port=0)
        cls.server.start()
        host, port = cls.server.get_host_and_port()
        cls.tmp = tempfile.mkdtemp()
        cls.env = mock.patch.dict(os.environ, {
            'AWS_ACCESS_KEY_ID': 'test', 'AWS_SECRET_ACCESS_KEY': 'test', 'AWS_DEFAULT_REGION': 'us-east-1',
            'AWS_ENDPOINT_URL': f'http://{host}:{port}', 'ACCELERATE_USE_CPU': 'true',
            'TWINKLE_REMOTE_CACHE_DIR': f'{cls.tmp}/cache', 'TWINKLE_REMOTE_STAGING_DIR': f'{cls.tmp}/stage'})
        cls.env.start()
        s3fs.S3FileSystem.clear_instance_cache()
        cls.fs = s3fs.S3FileSystem()
        try:
            cls.fs.mkdir('e2e')
        except FileExistsError:  # moto keeps its buckets process-wide
            pass

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.server.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _model(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordPiece
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        from twinkle import Platform, initialize
        from twinkle.model.transformers.transformers import TransformersModel
        patcher = mock.patch.object(Platform, 'get_local_device', lambda *args, **kwargs: 'cpu')
        patcher.start()
        self.addCleanup(patcher.stop)
        initialize(mode='local')
        base = os.path.join(self.tmp, 'base')
        config = Qwen2Config(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=2, pad_token_id=0)
        Qwen2ForCausalLM(config).save_pretrained(base)
        tokenizer = Tokenizer(WordPiece({'[PAD]': 0, '[UNK]': 1}, unk_token='[UNK]'))
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='[PAD]', unk_token='[UNK]').save_pretrained(base)
        return TransformersModel(model_id=base, mixed_precision='no', gradient_checkpointing=False)

    def test_a_failing_rank0_write_in_a_resave_raises_and_keeps_the_previous_checkpoint(self):
        from twinkle.utils import storage as st
        model = self._model()
        out = 's3://e2e/out'
        model.save('checkpoint-1', output_dir=out)  # a complete checkpoint
        self.fs.invalidate_cache()
        self.assertTrue(self.fs.exists(f'e2e/out/checkpoint-1/{st.MANIFEST}'))
        # Re-save the same name; a rank-0-only write after every collective fails.
        sealed_with = []
        real_seal = st.WriteLease.seal

        def seal(lease, error=None):
            sealed_with.append(lease._error)
            return real_seal(lease, error)

        with mock.patch('twinkle.model.transformers.transformers.write_task_head_checkpoint',
                        side_effect=OSError('disk full')), mock.patch.object(st.WriteLease, 'seal', seal):
            with self.assertRaisesRegex(OSError, 'disk full'):
                model.save('checkpoint-1', output_dir=out)
        # The failure went into the seal (where every rank exchanges it), not out of save() past the others.
        self.assertEqual([str(e) for e in sealed_with], ['disk full'])
        self.fs.invalidate_cache()
        self.assertFalse(self.fs.exists(f'e2e/out/checkpoint-1/{st.IN_PROGRESS}'))  # nothing went up: put back
        local = st.to_local(f'{out}/checkpoint-1')
        self.assertTrue(any(name.endswith('.safetensors') for name in os.listdir(local)))
