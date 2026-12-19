"""Layout of an ask context, shared by context.py and the providers.

context.build_full_context_string writes an ask context as

    persona                                    trusted, the same for every request in a server
    UNTRUSTED DISCORD CONTEXT: (emoji names)   the server's custom emoji names, sorted
    END UNTRUSTED DISCORD CONTEXT
    emoji usage sentence                       trusted
    Current time: <UTC timestamp>              from here on: different for every request
    UNTRUSTED DISCORD CONTEXT: (server, memories, people, replied-to message,
    question, channel messages, summary) END UNTRUSTED DISCORD CONTEXT

Providers insert their own trusted instructions (web search, Discord tools) with
place_instructions(), right before the first untrusted block, and append per-request
extras such as web evidence at the end. Every request in a server then starts with
the same bytes (persona, instructions, emoji list), which the model provider's
prefix cache can cover.

Contexts saved before this layout (retry records) have the time inside the persona
and a single untrusted block after it; their instructions land after the persona
the same way.
"""

UNTRUSTED_CONTEXT_START = "UNTRUSTED DISCORD CONTEXT:\n"
UNTRUSTED_CONTEXT_END = "END UNTRUSTED DISCORD CONTEXT"
CURRENT_TIME_LABEL = "Current time:"

# The first untrusted block always follows a blank line after the persona.
_FIRST_BLOCK = "\n\n" + UNTRUSTED_CONTEXT_START


def place_instructions(context_string: str, instructions: str) -> str:
    """Insert trusted provider instructions before the context's Discord data.

    Everything before the first untrusted block is trusted text written by
    context.py (the persona), so the instructions never end up inside Discord
    data, and they come before everything that changes per request. A context
    without an untrusted block (a raw prompt) gets them appended instead.
    """
    if not instructions:
        return context_string
    index = context_string.find(_FIRST_BLOCK)
    if index < 0:
        return context_string + instructions
    return context_string[:index] + instructions + context_string[index:]
