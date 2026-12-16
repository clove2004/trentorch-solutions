# Assemble Autograd Engine

Advanced | neural-networks | autograd

### The problem, from first principles

Every piece is now built: `Graph node (value + grad + backward fn)` gave every `Value` a local `_backward` rule and the ability to record its own parents. `Topological sort for backward pass` gave a way to order every node in a graph so processing it in reverse guarantees each node's OWN gradient is fully accumulated before it needs to push gradient further backward. This question is the payoff: wire those two pieces together into `backward(root)`, a single function that computes gradients for an ENTIRE expression, of any depth, with any amount of variable reuse, with one call.

This is, in miniature, exactly what `loss.backward()` does in real PyTorch, `03-tanh`, `04-softmax`, every hand-derived gradient this curriculum has written up to this point was doing, by hand, precisely what this one function now does automatically, for any expression built from `+` and `*`.

### From theory to code

Theory seeds the output node's gradient at `1.0` (the starting point, "how much does the output change with respect to itself"), builds the topological order from that output, and calls every node's `_backward` in REVERSE topological order, guaranteeing each node's gradient is complete before it's used to push gradient further back.

Implement `backward(root)` against that reasoning. The signature and docstring are already in the editor.

### Constraints

- Seed `root.grad = 1.0` before calling any `_backward`.
- Process nodes in REVERSE topological order (root first, leaves last).
- After `backward(root)` runs, every reachable `Value`'s `.grad` must be correct, verified against a finite-difference check or real PyTorch, not just "it runs without error."

### Hints

Open one at a time. Each gives away a little more than the last.

<details>
<summary>Hint 1</summary>

`build_topo_order(root)` (already imported) gives you the forward-dependency order; Python's `reversed(...)` turns that into the backward-processing order directly.

</details>

<details>
<summary>Hint 2</summary>

The whole function is four lines: get the topo order, set `root.grad = 1.0`, loop over `reversed(topo_order)`, call `node._backward()` each time.

</details>
