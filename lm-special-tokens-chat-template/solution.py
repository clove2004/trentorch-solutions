def render_chat(messages: list[dict], add_generation_prompt: bool = False) -> str:
    """Render messages as <|role|>\ncontent<|end|>\n, optionally ending with an open assistant header."""
    # TODO
    ans = []
    for mess in messages:
        role = mess["role"]
        content = mess["content"]
        ans.append(f"<|{role}|>\n{content}<|end|>\n")
    if add_generation_prompt:
        ans.append(f"<|assistant|>\n")
    return "".join(ans)
def split_on_specials(text: str, specials: list[str]) -> list[str]:
    """Split text so each special token is its own piece (longest match first); other text is kept as pieces."""
    # TODO
    sorted_specials = sorted(specials, key=len, reverse=True)
    ans = []
    i = 0
    n = len(text)
    res = []
    while i < n:
        matched = None
        for sp in sorted_specials:
            if sp and text.startswith(sp, i):
                matched = sp
                break 
        if matched is not None:
            if res:
                c = "".join(res)
                ans.append(c)
                res = []
            ans.append(matched)
            i += len(matched)
        else:
            res.append(text[i])
            i += 1
    if res:
        c = "".join(res)
        ans.append(c)
    return ans
