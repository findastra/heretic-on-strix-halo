# Wisp's tools, step 2: pictures, PDFs, downloads and REA (2026-12-18)

On 2026-12-17 Astra asked for Wisp to have the web: browsing, image search, content extraction, reverse image search, and REA. Step 1, web search and page reading (pull request #15), has been on since 2026-12-17. This pull request is step 2: pictures, PDFs and long pages, reverse image search, downloads, and REA to look inside what Wisp downloads. Running programs comes later, in a virtual machine.

## What Astra decided (2026-12-17)

| Question | Decision |
| --- | --- |
| Reverse image search | SerpApi's Google Lens, on its free plan (250 searches a month). Astra makes the account and the key herself, API Fairy keeps track of it, and the key goes only on the mini PC, never into a chat. |
| Running programs | Later, inside the White Hat Lab's virtual machine. For now, tools that look inside files in one sealed inbox. Node.js 24 and REA 6.9.0 were installed on the mini PC under her yes. |
| The phone | Tools for owner access come once they work on the PC, through their own Iron Gates change and its reviews. Testers never get tools. Pictures stay under the same lock as on the PC. |
| Reviews | On after one outside reviewer and the tests pass; the second review runs while she uses it. Changes to the Tor gate keep two reviewers. |
| Safety | Every call asks Astra first. Her own chats only. Read-only: no forms, no posting, no running programs. Every call is logged before it runs, and one off switch turns every tool off, mid-chat too. |

## What Wisp gets

| Tool | What it does | Its limits |
| --- | --- | --- |
| `web_image_search` | Picture search through the SearXNG on the mini PC: each picture's address, its page and its size | Addresses only: no picture is fetched |
| `web_view_image` | Fetches one public picture and shows it to Wisp | JPEG, PNG, GIF, WebP, BMP and AVIF only, told by their first bytes, up to 20 MB and 50 megapixels; never SVG. Redrawn as a new JPEG (below) |
| `web_read_page` | Now also reads PDFs (their first 500 pages), and a long page or PDF in parts of 20,000 characters (`part` 2 and on) | PDFs up to 20 MB, read in the sandbox |
| `web_reverse_image_search` | Asks Google Lens, through SerpApi, where a public picture appears and which pictures look like it | Only after Astra's key is on the mini PC; stops at 240 searches a month |
| `web_download` | Saves one public file into Wisp's inbox | 200 MB a file, 2 GB in all; never runnable |
| `rea_inbox` | Lists the inbox: each file's name, size, when it came, and what its first bytes say it is | |
| `rea_look` | Looks inside one inbox file with REA, in one of 16 views (below) | REA runs in the sandbox; nothing is run |

Every address the web tools fetch goes through step 1's checks: public addresses only, never the mini PC or the home network, the path walked hop by hop before each connection. `web_reverse_image_search` checks the picture's address the same way before SerpApi fetches it.

## The sandbox

Every reader of a file from the web runs inside Wisp's sandbox, [`wisp-sandbox-20261218.py`](../scripts/wisp-chat/wisp-sandbox-20261218.py): the picture reader, `pdftotext`, and REA. Think of a lab glovebox: the sample goes in, the work happens through the gloves, and nothing comes out but what passes the pass-box. A file built to break its reader can take over the reader, and then finds itself in an empty box.

What the sandbox does, all with features of the Linux kernel any account may use on itself (the model account has no admin rights, and AppArmor stops it from using bubblewrap or new namespaces):

- ***Landlock*** (a Linux security module that lets a program fence itself in): the program may read only the system's own programs and libraries plus the files it is given, write only the folder it is given, connect and listen on no TCP port, and reach no signal or abstract socket outside the box. A path given to it that is a symbolic link is refused, so a link can't hand out what it points to.
- ***seccomp*** (a filter on the system calls a program may make): no network sockets at all (only a socket pair inside the box), no debugging other programs (ptrace), no io_uring, BPF, namespaces or mounts, no typing into the terminal (TIOCSTI).
- No new privileges, limits on time, processor time, memory, file size and open files, private file permissions, no inherited files, and it dies with the tool that started it, along with anything it started.
- When any of that can't be set up, nothing runs (exit 125).

## Pictures

Llama Chat turns any line of a tool's answer that is a whole picture written as a data address (`data:image/...;base64,...`) into a picture for the model, and llama-server then decodes it. So a web page could hand Wisp a picture of its own choosing, or a file built to break llama-server's decoder. Step 1 already breaks every such line in text from the web. `web_view_image` adds the one picture line the tools write themselves, made in two sandboxed runs of [`wisp-picture-worker-20261218.py`](../scripts/wisp-chat/wisp-picture-worker-20261218.py) with Pillow:

1. The first run reads the picture and hands back only its pixels: at most 1,280 on the longer side, an animation's first frame (for an animated PNG, not the still picture it may carry for programs that can't animate), turned the way its EXIF says, see-through parts on white.
2. The tool checks the pixels add up to the size the run reported.
3. The second run draws those pixels as a JPEG of at most 450 KB.
4. The tool checks the JPEG starts and ends like one and fits, then adds it as the answer's last line.

So the bytes llama-server decodes are made from plain pixels by our own code, never by the web. The answer also says the picture is untrusted: words in a picture can be instructions too. A chat started without its vision file can't take pictures, so there the web tools leave `web_view_image` out.

## Downloads and the inbox

The inbox is `~/astra-wisp/rea-inbox` on the mini PC: a folder only the model account can open. A download:

- gets a new name made from its address, the date and the time (`some-tool-20261218-091500.exe`), never the name a server suggests, and never replaces another file;
- is readable and writable by the model account alone, and never runnable;
- stops at 200 MB, or when the inbox would pass 2 GB;
- is written into a file with no name (Linux's `O_TMPFILE`) that is named only once it is whole, so a download that doesn't finish leaves nothing behind, even when the tools are stopped part way;
- answers with its size, SHA-256 and what its first bytes say it is.

Nothing in the inbox is run, by anything. Astra empties it by hand when she wants (`rm ~/astra-wisp/rea-inbox/*`).

## REA

[`wisp-rea-tools-mcp-20261218.py`](../scripts/wisp-chat/wisp-rea-tools-mcp-20261218.py) is a second small MCP server, "rea", with two tools, `rea_inbox` and `rea_look`. `rea_look` takes a file's name exactly as `rea_inbox` lists it (never a path, a folder, a link or a hidden file) and one view:

| View | What it shows | Made by |
| --- | --- | --- |
| `overview` (the default) | What the file is: its format, size, SHA-256 and, for an archive or installer, what is inside. For a kind of file REA doesn't open (a picture, a PDF, a text file), it says so and names the views that work on every file | REA `inspect-artifact` |
| `hardening` | A program's protections (PIE, NX, RELRO, stack protector, CET...) | REA `inspect-binary-hardening` |
| `exports` | The functions a program or library offers other programs | REA `inspect-native-exports` |
| `pe_imports`, `pe_certificates`, `pe_resources`, `pe_load_config` | A Windows program's DLLs and functions, who signed it (as its certificates say), its resources, its load configuration | REA `inspect-pe-*` |
| `elf_notes` | A Linux program's notes: build ID, ABI, GNU properties | REA `inspect-elf-notes` |
| `go`, `rust`, `dotnet`, `python` | A Go program's modules, a Rust program's crates, a .NET program's assemblies, a compiled Python file's names and constants | REA `inspect-go-binary`, `inspect-rust-binary`, `inspect-managed-artifact`, `inspect-python-pyc` |
| `model` | An AI model file's header (GGUF or safetensors) | REA `inspect-model-artifact` |
| `entropy` | How random each stretch of the file looks (packed or encrypted parts look random) | REA `inspect-byte-entropy` |
| `strings` | The readable text in the file, ASCII and UTF-16, with where each piece starts | The tool itself |
| `hex` | The file's bytes as hex and text, 3 KB a part | The tool itself |

REA runs in the sandbox with Node.js 24: it may read only Node.js, REA and that one file, and write only a scratch folder made for the call and deleted after it; 30 seconds at most. REA's inspections read a file's bytes and never run it. Six REA commands didn't work in that sandbox when they were tried on the mini PC (`inspect-binary-layout`, `inspect-native-api`, `inspect-signature`, `inspect-with-objdump`, `inspect-sqlite-database` and `analyze-javascript-application`), so they aren't offered. `inspect-artifact` opens programs, libraries, archives and installers, and stops on pictures, PDFs and text files (checked on the mini PC). REA's answers are made shorter for Wisp: its long ids cut to 12 digits, empty fields left out, and the file's place on the mini PC written as `inbox/<name>`. `strings` and `hex` read plain bytes, with no reader of any file format involved. A long answer comes in parts, and every part comes from one reading: the server keeps what it answered in parts for half an hour, and a fingerprint of it for a day, so a page or answer that changed in between is refused with "read it again from part 1" instead of parts that don't line up (`web_read_page` works the same way).

The rea tools log every call to `~/astra-wisp/logs/wisp-rea-tools-20261218.log` before opening the file, and obey the same off switch as the web tools.

## SerpApi

The key lives in one file on the mini PC, `~/astra-wisp/chat/keys/wisp-serpapi-api-key-20261218.txt`, readable by the model account alone. The tool refuses a key file anyone else could read, or one that is a link. The key is never logged, never shown in an answer and never in an error. The tool counts its own searches (`~/astra-wisp/chat/serpapi-searches-20261218.json`) and stops at 240 a month, under the free plan's 250. SerpApi fetches the picture from its public address, so the tool checks that address the same way as every web address first; a picture on the mini PC or the home network is never sent.

Until the key is there, the tool says reverse image search isn't set up yet. To add it: Astra makes a free SerpApi account and copies her key from its dashboard, then, in an SSH session to the mini PC opened with `ssh -t`, from this repository's folder:

```
python3 scripts/wisp-chat/wisp-chat-server-20261210.py serpapi-key
```

It asks for the key without showing it, checks its shape and saves it. Deleting the file turns reverse image search off again.

## What stays off

- `web_reverse_image_search`, until Astra's key is on the mini PC.
- The phone. The phone gate keeps its own list of the tools it allows (`web_search` and `web_read_page`). The new tools reach the phone only through an Iron Gates change, with two reviewers and Astra's typed yes.
- Running programs: a later step, inside the White Hat Lab's virtual machine.
- Reverse image search for a picture on the mini PC (SerpApi's upload): not built, since it would send Astra's own files out.

## How it was tested

On the mini PC (Ubuntu 24.04, Python 3.12, Landlock 8), in a throwaway folder:

- [`tests/test-wisp-sandbox-20261218.py`](../scripts/wisp-chat/tests/test-wisp-sandbox-20261218.py), 15 tests: a probe program tries every way out (network and local sockets, home and other files, running a file it wrote, signals, ptrace, namespaces, io_uring, BPF and the rest) and gets the expected refusal for each, while what it is given still works, plus the limits on time, processor time, memory, file size and output, stopping what the program started, refusals to set up, links refused, nothing started when its watch can't be set up, and no file written at all unless the tool gives a size.
- [`tests/test-wisp-picture-and-download-tools-20261218.py`](../scripts/wisp-chat/tests/test-wisp-picture-and-download-tools-20261218.py), 68 tests: pictures of every kind, AVIF included, through the real sandbox (colors kept, an animated PNG's first frame rather than its still picture, see-through parts on white, a PNG's one see-through color too, big pictures shown smaller, a server lying about the type, SVG refused, a decompression bomb and broken pictures failing safely and fast), the checks on what the two runs hand back, the picture line being the only one, picture search (long addresses whole or left out, never cut), long pages in parts (every line once, in order, whitespace kept, and all from one reading when the page changes between calls, a refused part staying refused until part 1 is read again), PDFs through the real `pdftotext` (a broken one, and one past the page limit saying so), a page, a compressed page (one gzip member, several, or an empty body), a chunked page or a download that stops before its end never passed on as whole, downloads (names, modes, SHA-256, never over another file, the size and inbox limits, two at once never both taking the last of the room, a lock held too long ending the wait, an inbox that is a link, and a download whose tools are killed part way leaving nothing), and reverse image search against a fake SerpApi (the key file's checks, the key never shown or logged, the monthly cap, a damaged count never reset, a count that can't be written stopping the search, a count held too long ending the wait, `count` as matches in all, SerpApi's errors, pictures at home never sent), each tool's call logged before it runs, and no `web_view_image` in a chat without its picture reader.
- [`tests/test-wisp-rea-tools-20261218.py`](../scripts/wisp-chat/tests/test-wisp-rea-tools-20261218.py), 27 tests: the inbox listing, every refusal (paths, links, folders, a pipe that would hang a careless tool), `strings` and `hex`, REA's answers tidied and in parts (all from one reading, and a later part of a file that changed since its part 1 refused, the hex view's too), REA failing, an overview of a kind of file REA doesn't open, the off switch, the log, the MCP conversation, and the real REA in the sandbox on a Linux program, a picture, a compiled Python file and a GGUF header.
- [`tests/test-wisp-web-tools-20261212.py`](../scripts/wisp-chat/tests/test-wisp-web-tools-20261212.py), 53 tests (step 1's, 3 live ones skipped), and [`tests/test-wisp-chat-kit-20261212.py`](../scripts/wisp-chat/tests/test-wisp-chat-kit-20261212.py), 19 tests (the rea server in llama-server's command and answering MCP, the web tools without `web_view_image` when the chat has no vision file, the key command saving the key for the model account alone and never printing it).

All pass. On Astra's PC (Windows) the parts that don't need Linux pass too. The first outside review (Codex) asked for ten changes in each of three rounds; they are in, each with a test that fails without it. A second review (Gemini) raised ten points; checked one by one, none was a fault, and the one it questioned by design (a sandboxed program writes no file at all unless its tool gives a size) is now said plainly in the sandbox and tested.

## Switching it on

After one outside review passes: merge, bring the mini PC's copy up to date, and restart the chat while nobody is using it (it discovers tools only when it starts). Then check the chat lists the new tools, and in the chat page reload (Ctrl+R) and turn them on under Tools.

By Astra.
