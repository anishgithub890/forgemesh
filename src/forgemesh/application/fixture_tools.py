from collections.abc import Mapping, Set
from itertools import islice
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from forgemesh.application.tools import ToolAuthorizationError, ToolRegistry
from forgemesh.inference.contracts import SearchCodeArgs


class ReadFixtureArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    path: Annotated[str, StringConstraints(min_length=1, max_length=256)]
    start_line: Annotated[int, Field(ge=1)]
    line_count: Annotated[int, Field(ge=1, le=50)]


def make_fixture_registry(sources: Mapping[str, str], *, allowed_tools: Set[str]) -> ToolRegistry:
    """Register read and search over a snapshot of the supplied text fixture."""
    fixture = dict(sources)

    def search_code(args: SearchCodeArgs) -> str:
        matches = (
            f"{label}:{number}: {line}"
            for label, source in fixture.items()
            for number, line in enumerate(source.splitlines(), 1)
            if args.query in line
        )
        return "\n".join(islice(matches, args.limit))

    def read_fixture(args: ReadFixtureArgs) -> str:
        if args.path not in fixture:
            raise ToolAuthorizationError("Requested path is not in the source fixture.")
        offset = args.start_line - 1
        return "\n".join(fixture[args.path].splitlines()[offset:offset + args.line_count])

    tools = ToolRegistry(allowed_tools=allowed_tools)
    tools.register("search_code", SearchCodeArgs, search_code, description="Search the text fixture.")
    tools.register("read_fixture", ReadFixtureArgs, read_fixture, description="Read a line range from the text fixture.")
    return tools
