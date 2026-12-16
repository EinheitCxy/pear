# HEI module boundaries

Keep all 15 existing python -m entry points and the documented Python APIs. The selected approach keeps command orchestration at the package root and moves reusable code to domain packages. A full command rename would require users to migrate scripts. Extracting only scenarios would leave the scene cycle and model coupling in place.

Shared code must not depend on Teacher collection or the viewer commands. Keep observation formats, prompts, motor commands, verification, stored data and resource contents unchanged. Limit changes to HEI and its documentation.
