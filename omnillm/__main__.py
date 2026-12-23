import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NoReturn

from omnillm import ChatResponse, LocalLLMManager, __version__
from omnillm.core.config import ConfigError
from omnillm.core.hardware import HardwareProfile
from omnillm.harness.benchmark import BenchmarkHarness, BenchmarkTarget
from omnillm.harness.eval import EvalHarness, EvalTestCase
from omnillm.harness.needle import NeedleHarness


def _describe_target(manager: LocalLLMManager, args: argparse.Namespace) -> str:
    target = manager.resolve(args.model, args.backend)
    return f"{target.alias} -> {target.ref}" if target.alias else target.ref


def _handle_chat(args: argparse.Namespace, manager: LocalLLMManager) -> None:
    session = manager.create_session(
        backend=args.backend,
        model=args.model,
        system_prompt=args.system,
        max_turns=args.max_turns,
        max_tokens_budget=args.max_tokens,
    )

    print(f"Omni-Local-LLM Interactive Chat [{_describe_target(manager, args)}]")
    print("Commands: /clear, /reset [prompt], /tokens, /system <prompt>, /exit\n")

    options: dict[str, Any] = {}
    if args.temperature is not None:
        options["temperature"] = args.temperature
    if args.filename:
        options["filename"] = args.filename

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue

            # Command handling
            if user_input.lower() in {"exit", "quit", "/exit", "/quit"}:
                print("Goodbye!")
                return
            if user_input == "/clear":
                session.clear()
                print("Chat history cleared (system prompt preserved).\n")
                continue
            if user_input.startswith("/reset"):
                parts = user_input.split(" ", 1)
                new_sys = parts[1] if len(parts) > 1 else None
                session.reset(new_sys)
                print("Session reset.\n")
                continue
            if user_input == "/tokens":
                print(f"Stored Turns: {session.turn_count} | Estimated Tokens: {session.estimated_tokens}\n")
                continue
            if user_input.startswith("/system"):
                parts = user_input.split(" ", 1)
                if len(parts) > 1:
                    session.reset(parts[1])
                    print(f"System prompt updated to: {parts[1]}\n")
                else:
                    print(f"Current system prompt: {session.system_prompt}\n")
                continue
            if user_input == "/help":
                print("Available commands:")
                print("  /clear          - Clear history, keep system prompt")
                print("  /reset [prompt] - Reset session completely with optional new system prompt")
                print("  /tokens         - Show active turns and estimated token count")
                print("  /system <text>  - Update or display system prompt")
                print("  /exit, /quit    - Exit the chat\n")
                continue

            print("AI: ", end="", flush=True)
            if not args.no_stream:
                for chunk in session.send(user_input, stream=True, **options):
                    print(chunk, end="", flush=True)
                print("\n")
            else:
                response = session.send(user_input, **options)
                print(f"{response.content}\n")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat...")
            return
        except Exception as error:
            print(f"\nError: {error}\n", file=sys.stderr)


def _handle_run(args: argparse.Namespace, manager: LocalLLMManager) -> None:
    prompt = args.prompt
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    if not prompt:
        print("Error: No prompt provided. Specify a prompt argument or pipe via stdin.", file=sys.stderr)
        sys.exit(1)

    options: dict[str, Any] = {}
    if args.temperature is not None:
        options["temperature"] = args.temperature
    if args.filename:
        options["filename"] = args.filename

    if args.stream:
        stream = manager.chat(
            backend=args.backend,
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            **options,
        )
        if isinstance(stream, Iterator):
            for chunk in stream:
                content = getattr(chunk, "content", "")
                if content:
                    print(content, end="", flush=True)
            print()
    else:
        response = manager.chat(
            backend=args.backend,
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            **options,
        )
        if isinstance(response, ChatResponse):
            print(response.content)


def _handle_models(args: argparse.Namespace, manager: LocalLLMManager) -> None:
    try:
        models = manager.list_models(backend=args.backend)
        aliases = {} if args.backend else manager.aliases
    except Exception as error:
        print(f"Error listing models: {error}", file=sys.stderr)
        sys.exit(1)

    if getattr(args, "json", False):
        payload = {
            "aliases": [
                {"name": name, "target": target.ref, "fallbacks": list(target.fallbacks)}
                for name, target in aliases.items()
            ],
            "models": [{"backend": backend, "model": model} for backend, model in models],
        }
        print(json.dumps(payload, indent=2))
        return

    if aliases:
        print(f"{'ALIAS':<15} {'TARGET':<45} {'FALLBACKS'}")
        print("-" * 78)
        for name, target in aliases.items():
            print(f"{name:<15} {target.ref:<45} {', '.join(target.fallbacks) or '-'}")
        print()

    if not models:
        print("No models detected.")
        return

    print(f"{'BACKEND':<15} {'MODEL'}")
    print("-" * 50)
    for backend, model in models:
        print(f"{backend:<15} {model}")


def _handle_bench(args: argparse.Namespace, manager: LocalLLMManager) -> None:
    harness = BenchmarkHarness(manager)
    targets: list[BenchmarkTarget] = []

    if args.targets:
        for t in args.targets.split(","):
            t = t.strip()
            if t:
                targets.append(BenchmarkTarget.from_spec(t))
    elif args.backend is None:
        targets.append(harness._target(args.model))
    else:
        targets.append(BenchmarkTarget(backend=args.backend, model=args.model))

    print(f"Running benchmark across {len(targets)} target(s) ({args.runs} runs each)...", file=sys.stderr)
    suite = harness.run(
        targets=targets,
        prompt=args.prompt,
        max_tokens=args.tokens,
        runs=args.runs,
        warmup=not args.no_warmup,
    )

    if args.json:
        print(json.dumps(suite.to_dict(), indent=2))
    else:
        print("\n" + suite.format_table() + "\n")


def _handle_eval(args: argparse.Namespace, manager: LocalLLMManager) -> None:
    if args.needle:
        needle_harness = NeedleHarness(manager)
        depths = [int(d.strip()) for d in args.depths.split(",")] if args.depths else (0, 25, 50, 75, 100)
        print(f"Running Needle in a Haystack evaluation on {_describe_target(manager, args)}...", file=sys.stderr)
        result = needle_harness.run(
            backend=args.backend,
            model=args.model,
            depths=depths,
            secret_code=args.secret_code,
        )
        print("\n" + result.format_table() + "\n")
        return

    eval_harness = EvalHarness(manager)
    if args.suite:
        try:
            test_cases = eval_harness.load_jsonl_suite(args.suite)
        except (OSError, ValueError, ImportError) as error:
            _suite_error(error)
    else:
        # Default built-in reasoning & instruction following test suite
        test_cases = [
            EvalTestCase(
                name="Capital of France",
                prompt="What is the capital of France? Reply in one word.",
                expected_pattern=r"Paris",
            ),
            EvalTestCase(
                name="Simple Arithmetic",
                prompt="Compute 45 + 55. Reply with just the numeric answer.",
                expected_pattern=r"100",
            ),
            EvalTestCase(
                name="JSON Object adherence",
                prompt="Return a JSON object with keys 'status' (value 'ok') and 'code' (value 200).",
                expected_pattern=r'"status":\s*"ok"',
            ),
        ]

    print(
        f"Running evaluation suite ({len(test_cases)} tests) on {_describe_target(manager, args)}...",
        file=sys.stderr,
    )
    suite_result = eval_harness.run_suite(backend=args.backend, model=args.model, test_cases=test_cases)

    if args.json:
        print(json.dumps(suite_result.to_dict(), indent=2))
    else:
        print("\n" + suite_result.format_table() + "\n")


def _handle_serve(args: argparse.Namespace, manager: LocalLLMManager) -> None:
    try:
        import uvicorn

        from omnillm.server import create_app
    except ImportError:
        print("The API server requires optional dependencies: install omni-local-llm[server]", file=sys.stderr)
        sys.exit(1)

    api_key = _serve_api_key(args)
    allow_downloads = True if getattr(args, "allow_downloads", False) else None  # None: $OMNILLM_ALLOW_DOWNLOADS
    app = create_app(
        manager=manager,
        allowed_hosts=_serve_allowed_hosts(args),
        api_key=api_key,
        allow_downloads=allow_downloads,
    )
    print(f"Starting Omni-Local-LLM OpenAI-Compatible API on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


def _serve_api_key(args: argparse.Namespace) -> str | None:
    """The key clients must send: --api-key-file, else $OMNILLM_API_KEY (None: no key). Warns when exposed without one."""
    import os

    from omnillm.server import API_KEY_ENV, LOOPBACK_HOSTS

    key_file = getattr(args, "api_key_file", None)
    if key_file:
        try:
            key = Path(key_file).read_text(encoding="utf-8").strip()
        except OSError as error:
            print(f"Error: Cannot read --api-key-file: {error}", file=sys.stderr)
            sys.exit(2)
        if not key:
            print(f"Error: --api-key-file {key_file} is empty.", file=sys.stderr)
            sys.exit(2)
        return key
    key = os.environ.get(API_KEY_ENV, "").strip()
    if key:
        return key
    if args.host not in LOOPBACK_HOSTS:
        print(
            f"Warning: No API key set while listening on {args.host}: anyone who can reach this port can use your models. "
            "Set OMNILLM_API_KEY or pass --api-key-file.",
            file=sys.stderr,
        )
    return None


def _serve_allowed_hosts(args: argparse.Namespace) -> list[str] | None:
    """Host headers to accept: --allowed-host, else $OMNILLM_ALLOWED_HOSTS, else loopback plus the bind address."""
    import os
    import socket

    from omnillm.server import ALLOWED_HOSTS_ENV, LOOPBACK_HOSTS

    if getattr(args, "allowed_host", None):
        return list(args.allowed_host)
    if os.environ.get(ALLOWED_HOSTS_ENV):
        return None
    host = args.host
    if host in LOOPBACK_HOSTS:
        return list(LOOPBACK_HOSTS)
    if host in ("0.0.0.0", "::", ""):
        names = [*LOOPBACK_HOSTS, socket.gethostname()]
        print(
            f"Warning: Listening on all interfaces. Accepting Host headers: {', '.join(names)}. "
            "Add --allowed-host <name-or-IP> for each address clients use (or '*' to accept any).",
            file=sys.stderr,
        )
        return names
    return [*LOOPBACK_HOSTS, host]


def _handle_mcp(args: argparse.Namespace, manager: LocalLLMManager | None = None) -> None:
    import importlib

    # Only a missing MCP SDK gets the install hint; any other ImportError is a real bug and should surface.
    try:
        importlib.import_module("mcp.server.mcpserver")
    except ImportError:
        print("The MCP server requires optional dependencies: install omni-local-llm[mcp]", file=sys.stderr)
        sys.exit(1)

    from omnillm.mcp_server import run_mcp_server

    run_mcp_server(manager if manager is not None else build_manager(args))


def _handle_fit(args: argparse.Namespace, manager: LocalLLMManager | None = None) -> None:
    from omnillm.core.errors import OmniLLMError
    from omnillm.core.fit import (
        alias_snippet,
        analyze_model_fit,
        emit_fit_config,
        pull_quant,
        save_alias,
        select_result,
    )
    from omnillm.core.hardware import QuantFitStatus, status_tag, suggest_models_for_hardware

    hardware = _hardware_from_args(args)

    if not args.model:
        if getattr(args, "emit", None):
            print("Error: --emit requires a model argument.", file=sys.stderr)
            sys.exit(2)
        suggestions = suggest_models_for_hardware(hardware)
        if args.json:
            print(json.dumps({"hardware": hardware.to_dict(), "suggestions": suggestions}, indent=2))
            return

        width = 84
        print("\n".join(hardware.profile_lines(width=width)))
        print("-" * width)
        print("\nModel Compatibility Matrix for Your Machine:")
        print(f"{'MODEL':<20} {'SIZE':<8} {'FIT TARGET':<40} {'QUANT':<10} {'EST. MEMORY'}")
        print("-" * width)
        for s in suggestions:
            target_str = str(s["target"])
            if target_str == QuantFitStatus.PARTIAL.value:
                target_str = f"GPU+CPU ({s['n_gpu_layers']} layers on GPU)"
            fit_cell = f"{status_tag(QuantFitStatus(s['target'])):<7} {target_str:<32}"
            print(
                f"{s['model']:<20} {s['params']:<8} {fit_cell} {s['recommended_quant'] or 'N/A':<10} {s['required_gb']:.2f} GB"
            )
        print("-" * width)
        print("\nTip: Run 'omnillm fit <model>' with a Hugging Face repo (e.g. unsloth/Qwen3-8B-GGUF), an installed")
        print("   Ollama model, a config alias, or a .gguf file for an exact per-quant breakdown.")
        return

    try:
        rec = analyze_model_fit(
            args.model,
            context_length=args.context,
            manager=manager,
            hardware=hardware,
            kv_cache_type=getattr(args, "kv_cache", "f16"),
            offline=getattr(args, "offline", False),
            param_count_b=args.params,
        )
    except (OmniLLMError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    pull = getattr(args, "pull", False)
    quant = getattr(args, "quant", None)
    alias_name = getattr(args, "save_alias", None)
    emit_target = getattr(args, "emit", None)
    if not args.json:
        print("\n" + rec.format_table() + "\n")
    if alias_name and not pull:
        try:
            result = select_result(rec, quant)
            saved = save_alias(rec, result, alias_name, _alias_config_path(args))
            emitted = emit_fit_config(rec, result, emit_target) if emit_target else None
        except (OmniLLMError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            sys.exit(1)
        if args.json:
            payload = rec.to_dict()
            if emitted is not None:
                payload["emit"] = emitted
            print(json.dumps(payload, indent=2))
            return
        print(f"Saved alias '{alias_name}' ({result.quant}) to {_display_path(saved)}. It downloads on first use:")
        print(f'   omnillm run --model {alias_name} "Hello!"')
        if emitted is not None:
            print("\n" + emitted)
        return
    if not pull:
        emitted = None
        if emit_target:
            try:
                result = select_result(rec, quant)
                emitted = emit_fit_config(rec, result, emit_target)
            except (OmniLLMError, ValueError) as error:
                print(f"Error: {error}", file=sys.stderr)
                sys.exit(1)
        if args.json:
            payload = rec.to_dict()
            if emitted is not None:
                payload["emit"] = emitted
            print(json.dumps(payload, indent=2))
        elif emitted is not None:
            print(emitted)
        elif rec.source == "huggingface-gguf" and rec.recommended is not None:
            print(
                f"Download it with: omnillm fit {args.model} --pull --save-alias <name>"
                + (f" --context {rec.context_length}" if args.context else "")
            )
        return

    try:
        path, result = pull_quant(rec, quant, progress=lambda name: print(f"Downloading {name} ...", file=sys.stderr))
        emitted = emit_fit_config(rec, result, emit_target, model_path=path) if emit_target else None
    except (OmniLLMError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        payload = {**rec.to_dict(), "downloaded": {"quant": result.quant, "path": str(path)}}
        if emitted is not None:
            payload["emit"] = emitted
        print(json.dumps(payload, indent=2))
        return
    print(f"{result.quant} downloaded to {_display_path(path)}\n")
    if emitted is not None:
        print(emitted + "\n")
    if alias_name:
        try:
            saved = save_alias(rec, result, alias_name, _alias_config_path(args))
        except (OmniLLMError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            sys.exit(1)
        print(f"Saved alias '{alias_name}' to {_display_path(saved)}. Run it with:")
        print(f'   omnillm run --model {alias_name} "Hello!"')
        return
    if emitted is not None:
        return
    print("Use it:")
    print(f"  omnillm chat --backend llama.cpp --model {rec.repo} --filename {result.files[0]}\n")
    print("Or add this alias to omnillm.toml (or pass --save-alias NAME) and run `omnillm chat --model <alias>`:\n")
    print("  " + alias_snippet(rec, result).replace("\n", "\n  ") + "\n")


def _share(text: str) -> float:
    """argparse type for a fraction between 0 and 1 (also accepts a percentage like 50%)."""
    try:
        value = float(text[:-1]) / 100 if text.endswith("%") else float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number between 0 and 1, got {text!r}") from None
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"expected a number between 0 and 1, got {text!r}")
    return value


def _memory_size(text: str) -> float:
    """argparse type for a memory size in GB: 24, 24GB or 24G (0 allowed: --vram 0 means no GPU)."""
    number = text.strip().upper().removesuffix("B").removesuffix("G")
    try:
        value = float(number)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a size in GB like 24 or 24GB, got {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a size of 0 or more, got {text!r}")
    return value


def _hardware_from_args(args: argparse.Namespace) -> HardwareProfile:
    """This machine, with any memory given by --vram, --ram or --unified in place of what was detected."""
    from omnillm.core.hardware import detect_hardware, override_hardware

    try:
        return override_hardware(
            detect_hardware(),
            vram_gb=getattr(args, "vram", None),
            ram_gb=getattr(args, "ram", None),
            unified=getattr(args, "unified", False),
        )
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(2)


def _disk_size(text: str) -> float:
    """argparse type for a size like 20GB (in GB)."""
    from omnillm.harness.pick_suggest import parse_size_gb

    try:
        return parse_size_gb(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _confirm(question: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        print("Error: Downloads need confirmation: add --yes to run without a terminal.", file=sys.stderr)
        sys.exit(2)
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def _pick_refs(args: argparse.Namespace, manager: LocalLLMManager) -> list[str]:
    from omnillm.harness.pick import discover_candidates

    refs = [ref.strip() for ref in args.models.split(",") if ref.strip()] if args.models else []
    refs = refs or discover_candidates(manager)
    if not refs and not args.suggest:
        print(
            "Error: No candidates: no aliases in your config and no installed Ollama models "
            "(is `ollama serve` running?). Pass --models to list them, or --suggest to see models worth downloading.",
            file=sys.stderr,
        )
        sys.exit(1)
    return refs


def _print_pick_plan(
    args: argparse.Namespace,
    candidates: list[Any],
    hardware: Any,
    cases: int,
    download_gb: float,
    free_gb: float | None,
) -> None:
    from omnillm.harness.pick import format_plan
    from omnillm.harness.pick_suggest import pending_downloads

    runnable = [c for c in candidates if c.status == "pending"]
    downloads = pending_downloads(candidates)
    if args.json:
        downloads_info = {"count": len(downloads), "total_gb": round(download_gb, 2), "free_gb": free_gb}
        payload = {"context_length": args.context, "candidates": [c.to_dict() for c in candidates]}
        print(json.dumps({**payload, "downloads": downloads_info}, indent=2))
        return
    print("\n" + format_plan(candidates, hardware, args.context) + "\n")
    installed = len(runnable) - len(downloads)
    if installed:
        print(f"Would measure {installed} installed candidate(s) on {cases} case(s).")
    if downloads:
        free = f" ({free_gb:.0f} GB free)" if free_gb is not None else ""
        print(f"Suggested downloads: {len(downloads)} model(s), ~{download_gb:.1f} GB{free}.")
        if not args.pull:
            budget = f"{max(1, round(download_gb + 0.5))}GB"
            print(f"Download and measure them with: --pull --disk-budget {budget}")
    elif args.suggest and not any(c.suggested for c in candidates):
        print("Nothing to suggest: every catalog model that runs well here is installed already, or none fits.")


def _suite_error(error: Exception) -> NoReturn:
    hint = " (or try the built-in one: --suite starter)" if isinstance(error, FileNotFoundError) else ""
    print(f"Error: Cannot load suite: {error}{hint}", file=sys.stderr)
    sys.exit(2)


def _handle_pick(args: argparse.Namespace, manager: LocalLLMManager) -> None:
    from omnillm.core.errors import OmniLLMError
    from omnillm.harness.pick import PickHarness, limit_candidates, pick_alias_table, save_pick_alias
    from omnillm.harness.pick_suggest import (
        MIN_FREE_DISK_GB,
        download_candidates,
        free_disk_gb,
        ollama_backend,
        pending_downloads,
        remove_downloads,
        select_downloads,
        suggest_candidates,
    )

    try:
        test_cases = EvalHarness.load_jsonl_suite(args.suite)
    except (OSError, ValueError, ImportError) as error:
        _suite_error(error)
    if not test_cases:
        print(f"Error: Suite {args.suite} has no test cases.", file=sys.stderr)
        sys.exit(2)
    if args.pull and not args.suggest:
        print("Error: --pull downloads suggested models: add --suggest.", file=sys.stderr)
        sys.exit(2)
    if args.pull and args.disk_budget is None:
        print(
            "Error: --pull needs --disk-budget (e.g. --disk-budget 20GB): the most this run may download.",
            file=sys.stderr,
        )
        sys.exit(2)

    manual = any(getattr(args, flag, None) not in (None, False) for flag in ("vram", "ram", "unified"))
    harness = PickHarness(manager, hardware=_hardware_from_args(args) if manual else None)
    candidates = harness.plan(_pick_refs(args, manager), context_length=args.context, kv_cache_type=args.kv_cache)
    hardware = harness.hardware
    assert hardware is not None  # set by plan()
    if harness.reclaimed_vram_gb >= 0.1:
        print(
            f"Note: Counting {harness.reclaimed_vram_gb:.1f} GB of VRAM held by models Ollama has loaded as free: "
            "Ollama unloads them when the next model needs the room.",
            file=sys.stderr,
        )

    backend: str | None = None
    if args.suggest:
        try:
            backend = ollama_backend(manager)
            suggestions = suggest_candidates(
                manager, hardware, candidates, context_length=args.context, kv_cache_type=args.kv_cache, backend=backend
            )
        except OmniLLMError as error:
            print(f"Error: Cannot suggest models: {error}", file=sys.stderr)
            sys.exit(1)
        if args.disk_budget is not None:
            select_downloads(suggestions, args.disk_budget)
        candidates += suggestions
    if args.max_candidates is not None:
        limit_candidates(candidates, args.max_candidates)

    runnable = [c for c in candidates if c.status == "pending"]
    downloads = pending_downloads(candidates)
    download_gb = sum(c.download_gb or 0.0 for c in downloads)
    free_gb = free_disk_gb(manager, backend) if downloads and backend else None
    if args.dry_run or not runnable or (downloads and not args.pull):
        _print_pick_plan(args, candidates, hardware, len(test_cases), download_gb, free_gb)
        if not runnable:
            print("Error: Nothing to measure: no candidate fits this machine.", file=sys.stderr)
            sys.exit(1)
        return

    say = lambda message: print(message, file=sys.stderr)  # noqa: E731
    if downloads:
        if free_gb is not None and free_gb - download_gb < MIN_FREE_DISK_GB:
            print(
                f"Error: Not enough disk space: the downloads need ~{download_gb:.1f} GB and {free_gb:.1f} GB is free "
                f"(pick keeps {MIN_FREE_DISK_GB:.0f} GB spare). Lower --disk-budget.",
                file=sys.stderr,
            )
            sys.exit(1)
        free = f", {free_gb:.0f} GB free" if free_gb is not None else ""
        say(f"\nWill download (~{download_gb:.1f} GB{free}):")
        for c in downloads:
            say(f"  {c.target.model:<22} ~{c.download_gb or 0:.1f} GB  {c.placement}")
        cleanup = "kept (--keep)" if args.keep else "removed afterwards"
        question = (
            f"Download {len(downloads)} model(s) and measure {len(runnable)} candidate(s)? "
            f"Downloaded models that don't win are {cleanup}."
        )
        if not _confirm(question, args.yes):
            print("Cancelled; nothing was downloaded.", file=sys.stderr)
            sys.exit(1)

    try:
        if downloads:
            download_candidates(
                manager,
                candidates,
                budget_gb=args.disk_budget,
                hardware=hardware,
                context_length=args.context,
                kv_cache_type=args.kv_cache,
                analyze=harness._analyze,
                progress=say,
            )
        measured = [c for c in candidates if c.status == "pending"]
        say(
            f"Measuring {len(measured)} candidate(s): {len(test_cases)} case(s) and {args.bench_runs} benchmark "
            "run(s) each."
        )
        report = harness.run(
            candidates,
            test_cases,
            context_length=args.context,
            prefer=args.prefer,
            min_pass=args.min_pass,
            bench_tokens=args.bench_tokens,
            bench_runs=args.bench_runs,
            suite_name=Path(args.suite).name,
            progress=say,
        )
    except KeyboardInterrupt:
        fetched = [c.target.model for c in candidates if c.downloaded]
        if fetched:
            say(f"\nInterrupted. Kept what this run downloaded: {', '.join(fetched)}")
            say(f"Remove them with: ollama rm {' '.join(fetched)}")
        sys.exit(130)
    winner = report.recommended
    removed, remove_errors = ([], []) if args.keep else remove_downloads(manager, candidates, winner)

    saved: Path | None = None
    if args.save_alias and winner is not None:
        try:
            saved = save_pick_alias(winner, args.context, args.save_alias, _alias_config_path(args))
        except (OmniLLMError, ValueError, TypeError) as error:
            print(f"Error: {error}", file=sys.stderr)
            sys.exit(1)

    if args.json:
        payload = report.to_dict()
        payload["saved_alias"] = {"name": args.save_alias, "path": str(saved)} if saved else None
        print(json.dumps(payload, indent=2))
    else:
        # With --markdown, stdout is only the report, so it can be piped into a file or an issue.
        print(report.to_markdown() if args.markdown else "\n" + report.format_table() + "\n")
        out = sys.stderr if args.markdown else sys.stdout
        if saved is not None:
            print(f"Saved alias '{args.save_alias}' to {_display_path(saved)}. Run it with:", file=out)
            print(f'   omnillm run --model {args.save_alias} "Hello!"', file=out)
        elif winner is not None:
            table = pick_alias_table(winner, args.context, "picked")
            print("Add it to omnillm.toml (or pass --save-alias NAME next time):\n", file=out)
            print("  " + table.replace("\n", "\n  ") + "\n", file=out)
    _report_downloads(candidates, winner, removed, remove_errors)
    if args.save_alias and winner is None:
        print("Error: Nothing saved: there is no recommendation.", file=sys.stderr)
        sys.exit(1)


def _report_downloads(candidates: list[Any], winner: Any, removed: list[Any], errors: list[tuple[Any, str]]) -> None:
    """What happened to the models this run downloaded (on stderr, so --json output stays clean)."""
    if removed:
        freed = sum(c.download_gb or 0.0 for c in removed)
        names = ", ".join(c.target.model for c in removed)
        print(f"Removed {len(removed)} downloaded model(s) that didn't win (~{freed:.1f} GB): {names}", file=sys.stderr)
        print("   Get one back with `ollama pull <model>`, or rerun with --keep to keep them.", file=sys.stderr)
    for candidate, error in errors:
        model = candidate.target.model
        print(f"Warning: Couldn't remove {model}: {error}. Remove it with: ollama rm {model}", file=sys.stderr)
    kept = [c.target.model for c in candidates if c.downloaded and not c.removed]
    if kept:
        print(f"Downloaded and kept: {', '.join(kept)}", file=sys.stderr)


def _display_path(path: Path) -> str:
    """Shortens paths for display: ./relative under the working directory, ~/... under the home directory."""
    resolved = Path(path).expanduser().resolve()
    for base, prefix in ((Path.cwd().resolve(), "./"), (Path.home().resolve(), "~/")):
        if resolved.is_relative_to(base):
            return prefix + str(resolved.relative_to(base))
    return str(path)


def _alias_config_path(args: argparse.Namespace) -> Path:
    """The config file in effect (so a user config isn't shadowed), else ./omnillm.toml."""
    from omnillm.core.config import LOCAL_CONFIG_NAME, find_config_file

    return find_config_file(getattr(args, "config", None)) or Path.cwd() / LOCAL_CONFIG_NAME


def build_parser() -> argparse.ArgumentParser:
    # Shared options. SUPPRESS keeps a subcommand from overwriting a value given before the subcommand name.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="Path to an omnillm.toml config (default: $OMNILLM_CONFIG, ./omnillm.toml, ~/.config/omnillm/config.toml)",
    )
    common.add_argument(
        "--base-url",
        default=argparse.SUPPRESS,
        help="Use an OpenAI-compatible server (e.g. http://localhost:1234/v1 for LM Studio) without a config file",
    )
    common.add_argument("--api-key", default=argparse.SUPPRESS, help="API key for --base-url")
    # Memory to use instead of what was detected, for `fit` and `pick`.
    memory = argparse.ArgumentParser(add_help=False)
    memory.add_argument(
        "--vram",
        type=_memory_size,
        metavar="GB",
        help="GPU memory to plan for instead of the detected one: for AMD or Intel GPUs, which aren't detected, "
        "or a card you don't have (e.g. --vram 24). 0 means no GPU",
    )
    memory.add_argument(
        "--ram", type=_memory_size, metavar="GB", help="System RAM to plan for instead of the detected amount"
    )
    memory.add_argument(
        "--unified",
        action="store_true",
        help="Plan for Apple Silicon unified memory, shared with --ram (e.g. --unified --ram 64 for a 64 GB Mac)",
    )
    parser = argparse.ArgumentParser(
        prog="omnillm",
        description="Omni-Local-LLM: Unified local LLM CLI, server, and evaluation harness.",
        parents=[common],
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    backend_help = "Backend name (default: taken from the model alias or 'backend/model' prefix, else ollama)"
    model_help = "Model: an alias, 'backend/model', or a model name"
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    # 1. Chat
    chat_p = subparsers.add_parser("chat", help="Start an interactive chat session", parents=[common])
    chat_p.add_argument("--backend", default=None, help=backend_help)
    chat_p.add_argument("--model", required=True, help=model_help)
    chat_p.add_argument("--filename", help="GGUF filename for llama.cpp")
    chat_p.add_argument("--system", help="System prompt")
    chat_p.add_argument("--temperature", type=float, help="Sampling temperature")
    chat_p.add_argument("--no-stream", action="store_true", help="Disable streaming output")
    chat_p.add_argument("--max-turns", type=int, help="Maximum conversational turns to retain")
    chat_p.add_argument("--max-tokens", type=int, help="Context token budget for sliding-window pruning")

    # 2. Run (one-shot)
    run_p = subparsers.add_parser("run", help="Execute a one-shot prompt from argument or stdin", parents=[common])
    run_p.add_argument("prompt", nargs="?", default="", help="Prompt text")
    run_p.add_argument("--backend", default=None, help=backend_help)
    run_p.add_argument("--model", required=True, help=model_help)
    run_p.add_argument("--filename", help="GGUF filename for llama.cpp")
    run_p.add_argument("--temperature", type=float, help="Sampling temperature")
    run_p.add_argument("--stream", action="store_true", help="Stream the response")

    # 3. Models
    models_p = subparsers.add_parser("models", help="List aliases and models from all backends", parents=[common])
    models_p.add_argument("--backend", help="Only list models from this backend")
    models_p.add_argument("--json", action="store_true", help="Output aliases and models as JSON")

    # 4. Benchmark
    bench_p = subparsers.add_parser("bench", help="Benchmark performance (TTFT and throughput)", parents=[common])
    bench_p.add_argument(
        "--targets", help="Comma-separated aliases or 'backend/model' refs (e.g. 'coder,ollama/llama3')"
    )
    bench_p.add_argument("--backend", default=None, help=backend_help)
    bench_p.add_argument("--model", default="llama3", help=model_help)
    bench_p.add_argument("--prompt", default="Explain the theory of relativity in 3 sentences.", help="Prompt")
    bench_p.add_argument("--tokens", type=int, default=128, help="Maximum tokens to generate")
    bench_p.add_argument("--runs", type=int, default=3, help="Number of benchmark iterations")
    bench_p.add_argument("--no-warmup", action="store_true", help="Skip initial warmup run")
    bench_p.add_argument("--json", action="store_true", help="Output raw JSON metrics")

    # 5. Eval
    eval_p = subparsers.add_parser(
        "eval", help="Run model evaluations, test suites, or needle-in-haystack", parents=[common]
    )
    eval_p.add_argument("--backend", default=None, help=backend_help)
    eval_p.add_argument("--model", required=True, help=model_help)
    eval_p.add_argument("--suite", help="JSONL test suite (format: docs/harness.md), or 'starter' for a built-in one")
    eval_p.add_argument("--needle", action="store_true", help="Run Needle-In-A-Haystack context evaluation")
    eval_p.add_argument("--secret-code", default="BLUE-TITAN-42", help="Secret needle password")
    eval_p.add_argument("--depths", default="0,25,50,75,100", help="Comma-separated depths for needle test")
    eval_p.add_argument("--json", action="store_true", help="Output raw JSON results")

    # 6. Serve
    serve_p = subparsers.add_parser("serve", help="Launch the OpenAI-compatible FastAPI server", parents=[common])
    serve_p.add_argument("--host", default="127.0.0.1", help="Host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Port number")
    serve_p.add_argument(
        "--allowed-host",
        action="append",
        metavar="HOST",
        help="Accept requests with this Host header (repeatable; '*.domain' wildcards, '*' for any). "
        "Defaults to loopback names plus the bind address, to block DNS-rebinding attacks.",
    )
    serve_p.add_argument(
        "--api-key-file",
        metavar="PATH",
        help="Require clients to send the key in this file as 'Authorization: Bearer <key>' "
        "(default: $OMNILLM_API_KEY; no key if unset). /health stays public.",
    )
    serve_p.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Let API requests download models that aren't installed (Ollama pulls, Hugging Face GGUFs). "
        "Off by default; also enabled by OMNILLM_ALLOW_DOWNLOADS=1.",
    )

    # 7. Fit (Hardware & Quantization Recommender)
    fit_p = subparsers.add_parser(
        "fit",
        help="Check which quantization of a model fits this machine (and download it)",
        parents=[common, memory],
    )
    fit_p.add_argument(
        "model",
        nargs="?",
        default=None,
        help=(
            "Hugging Face repo (unsloth/Qwen3-8B-GGUF), installed Ollama model (llama3.2:3b), config alias, "
            ".gguf file, or a name to estimate (llama-3.1-8b)"
        ),
    )
    fit_p.add_argument(
        "--context", type=int, default=None, help="Context window in tokens (default: alias n_ctx or 4096)"
    )
    fit_p.add_argument(
        "--kv-cache",
        default="f16",
        choices=["f16", "q8_0", "q4_0"],
        help="KV cache type (llama.cpp --cache-type-k/v, Ollama OLLAMA_KV_CACHE_TYPE)",
    )
    fit_p.add_argument("--pull", action="store_true", help="Download the recommended GGUF (Hugging Face repos)")
    fit_p.add_argument(
        "--quant",
        help="With --pull, --save-alias, or --emit: use this quant instead of the recommendation (e.g. Q5_K_M)",
    )
    fit_p.add_argument(
        "--emit",
        choices=["ollama", "llama-server"],
        help="Print a ready-to-run Ollama Modelfile or llama-server command for the recommended (or --quant) fit",
    )
    fit_p.add_argument("--offline", action="store_true", help="Don't query Hugging Face or Ollama; estimate only")
    fit_p.add_argument(
        "--save-alias",
        metavar="NAME",
        help="Save the recommended (or --quant) GGUF as an alias in your omnillm.toml (Hugging Face repos)",
    )
    fit_p.add_argument("--params", type=float, help="Explicit parameter count in billions (overrides auto-detection)")
    fit_p.add_argument("--json", action="store_true", help="Output raw JSON analysis")

    # 8. Pick (fit + eval + bench on the models you have)
    pick_p = subparsers.add_parser(
        "pick",
        help="Find which installed model is best for your own tasks (fit + eval + benchmark)",
        parents=[common, memory],
    )
    pick_p.add_argument(
        "--suite",
        required=True,
        help="JSONL suite of your tasks (format: docs/harness.md), or 'starter': 6 built-in mixed tasks to try it",
    )
    pick_p.add_argument(
        "--models",
        help="Comma-separated candidates: aliases or 'backend/model' refs "
        "(default: your aliases and every installed Ollama model)",
    )
    pick_p.add_argument(
        "--prefer",
        choices=["quality", "balanced", "speed"],
        default="balanced",
        help="quality: most passes. balanced (default): fastest model tied with the best on quality. "
        "speed: fastest model above --min-pass",
    )
    pick_p.add_argument("--context", type=int, default=4096, help="Context window every candidate runs with")
    pick_p.add_argument("--kv-cache", default="f16", choices=["f16", "q8_0", "q4_0"], help="KV cache type for fit")
    pick_p.add_argument(
        "--min-pass",
        type=_share,
        default=0.5,
        metavar="SHARE",
        help="Never recommend a model passing less than this share of the suite (default: 0.5)",
    )
    pick_p.add_argument("--max-candidates", type=int, metavar="N", help="Measure at most N candidates (in order)")
    pick_p.add_argument("--bench-tokens", type=int, default=128, help="Tokens per benchmark run (default: 128)")
    pick_p.add_argument("--bench-runs", type=int, default=3, help="Benchmark runs per model (default: 3)")
    pick_p.add_argument("--dry-run", action="store_true", help="Show the candidates and fit results; measure nothing")
    pick_p.add_argument("--save-alias", metavar="NAME", help="Save the recommended model as an alias in omnillm.toml")
    pick_output = pick_p.add_mutually_exclusive_group()
    pick_output.add_argument("--json", action="store_true", help="Output the full report as JSON")
    pick_output.add_argument(
        "--markdown",
        action="store_true",
        help="Output the report as GitHub-flavored Markdown (cannot be combined with --json)",
    )
    pick_p.add_argument(
        "--suggest",
        action="store_true",
        help="Also suggest popular models that fit and aren't installed, with download sizes (a preview; "
        "add --pull to download them)",
    )
    pick_p.add_argument(
        "--pull",
        action="store_true",
        help="With --suggest: download the suggestions within --disk-budget, measure them, and remove the ones "
        "that don't win",
    )
    pick_p.add_argument(
        "--disk-budget",
        type=_disk_size,
        metavar="SIZE",
        help="The most --pull may download, e.g. 20GB (required with --pull; largest suggestions first)",
    )
    pick_p.add_argument("--keep", action="store_true", help="With --pull: keep downloaded models that don't win")
    pick_p.add_argument("-y", "--yes", action="store_true", help="With --pull: don't ask before downloading")

    # 9. MCP server
    subparsers.add_parser(
        "mcp", help="Start a stdio MCP server exposing read-only fit/models/pick tools", parents=[common]
    )

    # Top-level fallback arguments for backwards compatibility (e.g. `python -m omnillm --model llama3`)
    parser.add_argument("--backend", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    parser.add_argument("--filename", help=argparse.SUPPRESS)
    parser.add_argument("--system", help=argparse.SUPPRESS)
    parser.add_argument("--temperature", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--no-stream", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-turns", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--max-tokens", type=int, help=argparse.SUPPRESS)

    return parser


def build_manager(args: argparse.Namespace) -> LocalLLMManager:
    """Loads the config file and applies an ad-hoc --base-url backend, if given."""
    manager = LocalLLMManager.from_config(getattr(args, "config", None))
    base_url = getattr(args, "base_url", None)
    if base_url:
        from omnillm.adapters.openai_adapter import OpenAICompatibleAdapter

        name = getattr(args, "backend", None) or "openai"
        api_key = getattr(args, "api_key", None)
        manager.register_backend(name, lambda: OpenAICompatibleAdapter(base_url, api_key=api_key, name=name))
        if hasattr(args, "backend"):
            args.backend = name
        manager.default_backend = name
    return manager


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        manager = build_manager(args)
    except ConfigError as error:
        print(f"Error: Config error: {error}", file=sys.stderr)
        sys.exit(2)

    if args.subcommand == "chat":
        _handle_chat(args, manager)
    elif args.subcommand == "run":
        _handle_run(args, manager)
    elif args.subcommand == "models":
        _handle_models(args, manager)
    elif args.subcommand == "bench":
        _handle_bench(args, manager)
    elif args.subcommand == "eval":
        _handle_eval(args, manager)
    elif args.subcommand == "serve":
        _handle_serve(args, manager)
    elif args.subcommand == "fit":
        _handle_fit(args, manager)
    elif args.subcommand == "pick":
        _handle_pick(args, manager)
    elif args.subcommand == "mcp":
        _handle_mcp(args, manager)
    else:
        # Fallback to chat if --model was provided at top-level
        if getattr(args, "model", None):
            _handle_chat(args, manager)
        else:
            parser.print_help()


if __name__ == "__main__":
    main()
