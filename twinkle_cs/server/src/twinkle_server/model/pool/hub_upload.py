# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.exceptions import RequestRejectedError, ResourceNotFoundError
from twinkle_server.lifecycle.envelope import envelope_from_record

from twinkle.hub import HubOperation
from twinkle.protocol.types.lifecycle import TaskEnvelope
from twinkle.protocol.types.model import UploadToHubRequest, UploadToHubResponse

logger = logging.getLogger(__name__.replace('twinkle_server', 'twinkle.server', 1))


async def submit_upload(router, token: str, body: UploadToHubRequest) -> TaskEnvelope:
    fingerprint = None
    if body.client_upload_id is None:
        request_id = f'req_{uuid.uuid4().hex}'
    else:
        # Scope the stable ID to the caller across sessions and replicas.
        identity = hmac.digest(token.encode(), body.client_upload_id.encode(), 'sha256')
        request_id = f'req_upload_{identity.hex()}'
        payload = json.dumps([body.checkpoint_dir, body.hub_model_id])
        fingerprint = hashlib.sha256(payload.encode()).hexdigest()

    async def upload():
        manager = create_checkpoint_manager(token)
        loop = asyncio.get_running_loop()

        async def record_progress(progress):
            try:
                async with asyncio.timeout(5):
                    await router.state.report_future_progress(request_id, progress)
            except Exception:
                # Progress is optional. Only the Hub result decides the upload outcome.
                logger.warning('Could not record progress for %s', request_id, exc_info=True)

        await record_progress({'stage': 'preparing'})

        def report(**progress):
            update = record_progress(progress)
            try:
                write = asyncio.run_coroutine_threadsafe(update, loop)
            except RuntimeError:
                update.close()
                logger.warning('Could not schedule progress for %s', request_id, exc_info=True)
                return
            try:
                write.result(timeout=5)
            except Exception:
                write.cancel()
                logger.warning('Could not finish recording progress for %s', request_id, exc_info=True)

        def transfer(folder):
            parsed = manager.parse_path(body.checkpoint_dir)
            hub_model_id = HubOperation.remove_source_type(body.hub_model_id)
            if not hub_model_id:
                # Unnamed destination: the caller's own namespace, the trained base, the upload time.
                run = (
                    manager.training_run_manager.get_with_permission(parsed.training_run_id)
                    if parsed is not None else None)
                name = ((run.base_model if run is not None and run.base_model else os.path.basename(folder))
                        or 'checkpoint').replace('/', '_')
                hub_model_id = (f'{HubOperation.user_name(body.hub_token or token)}/{name}-'
                                f'{time.strftime("%Y%m%d%H%M%S")}')
                logger.info('upload destination not given, using %s', hub_model_id)
            return hub_model_id, HubOperation.upload_checkpoint(
                repo_id=hub_model_id, folder_path=folder, token=body.hub_token or token, report=report)

        def pinned_transfer():
            with manager.hold_upload_dir(body.checkpoint_dir) as folder:
                return transfer(folder)

        hub_model_id, revision = await router.call_backend(pinned_transfer)
        parsed = manager.parse_path(body.checkpoint_dir)
        if parsed is not None:
            # The run listing says where its checkpoint was published.
            manager.record_hub_upload(parsed.training_run_id, hub_model_id, revision)
        return UploadToHubResponse(repo_id=hub_model_id, revision=revision)

    record = await router.state.get_future(request_id) if fingerprint is not None else None
    if record is None:
        await router.schedule_background_task(
            upload, task_type='upload_to_hub', token=token, request_id=request_id, submission_fingerprint=fingerprint)
        record = await router.state.get_future(request_id)
    if fingerprint is not None and record is not None:
        if record.get('owner_token') != token:
            raise ResourceNotFoundError('Unknown future')
        if record.get('submission_fingerprint') != fingerprint:
            raise RequestRejectedError('client_upload_id is already bound to a different checkpoint or repository')
    return envelope_from_record(request_id, record)
