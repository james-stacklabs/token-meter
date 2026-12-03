# Contributing

1. Keep `token_meter.py` strictly Python 3.9+ standard library with zero external dependencies.
2. Run the full test suite before opening a pull request:
   ```bash
   python3 -m unittest discover -s tests -v
   ```
3. Never commit personal conversation transcripts, session UUIDs, or local filesystem paths.
