# SkillProvider skill system

The skill system lets the Twinkle Auto agent dynamically load domain knowledge from external sources (Git repositories, APIs, local files) and inject it into the LLM system prompt.

## Architecture

| Class | Role |
|----|------|
| **Skill** | Data class holding a single skill's name, content, and source |
| **SkillProvider** | Abstract base class that fetches skills from a data source |
| **SkillManager** | Orchestrates multiple providers and aggregates skills for prompt injection |

## Skill data class

```python
@dataclasses.dataclass
class Skill:
    name: str       # short identifier (usually the file name without extension)
    content: str    # full Markdown content
    source: str     # provider name + relative path, for traceability
```

## Create a custom provider

Subclass `SkillProvider` and implement `name` and `fetch()`:

```python
from twinkle_client.skills.base import SkillProvider

class MySkillProvider(SkillProvider):

    @property
    def name(self) -> str:
        return 'my-skills'

    async def fetch(self) -> None:
        # Download/clone skill files into self.cache_dir
        # e.g. git clone, API download, file copy
        ...
```

The default `await load_skills()` scans `.md` files in `self.cache_dir` (skipping files named license / readme / contributing / changelog) and returns `Skill` objects. Override `_skills_root` when the directory to scan differs from the cache directory.

## SkillManager

```python
from twinkle_client.skills.manager import SkillManager

manager = SkillManager()
manager.register(my_provider)
manager.register(another_provider)

# Fetch and load all skills
skills = await manager.load_all()

# Format as content to inject into the LLM system prompt
prompt_section = manager.format_for_prompt()
```

### Key methods

| Method | Description |
|------|------|
| `register(provider)` | Add a skill provider |
| `load_all()` | Fetch and load from all providers |
| `format_for_prompt()` | Render skills in system-prompt format |
| `get_skill_names()` | List the names of loaded skills |

## Cache directory

By default, skills are cached in `~/.cache/twinkle/auto/skills/<provider_name>/`. Pass a `cache_dir` argument to the provider constructor to override it.
