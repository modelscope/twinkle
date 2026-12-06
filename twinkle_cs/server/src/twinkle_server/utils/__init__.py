# Copyright (c) ModelScope Contributors. All rights reserved.
"""Stateless helpers; re-export only device_utils/template_utils so importers do not
pull the OpenTelemetry SDK in through the queue/session-resource mixins."""
from .device_utils import auto_fill_device_group_visible_devices, wrap_builder_with_device_group_env
from .template_utils import get_template_for_model
