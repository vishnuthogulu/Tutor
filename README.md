# Tutor

🧮 **Maths Buddy** is a friendly maths tutor for school students. It gives hints, not answers, and rewards effort with stars and badges.

## Features
- **Solve my own problem:** type any maths problem and get guided hints (up to 3 per problem).
- **Practice 3 questions:** choose a topic and level, and work through three generated questions.
- **Fun extras:** a tutor mascot, star points, badges and fun facts.

## Run locally
1. Install the packages:
   ```
   pip install -r requirements.txt
   ```
2. Create a `.env` file in this folder with your key:
   ```
   ANTHROPIC_API_KEY=your-key-here
   ```
3. Start the app:
   ```
   python -m streamlit run app.py
   ```
   Then open http://localhost:8501.

To use it from another device on the same Wi-Fi, run `python -m streamlit run app.py --server.address 0.0.0.0` and open `http://<your-computer-IP>:8501` on that device.

## Deploy on Streamlit Community Cloud
1. Sign in at https://share.streamlit.io and click **Create app**.
2. Pick this repository, and set the main file to `app.py`.
3. In the app's **Settings > Secrets**, add:
   ```
   ANTHROPIC_API_KEY = "your-key-here"
   ```

Never commit your `.env` file or `.streamlit/secrets.toml`. Both are listed in `.gitignore`.

## Files
- `app.py`: the browser app (Streamlit).
- `system.py`: the terminal version of the tutor.
- `.streamlit/config.toml`: the light theme and colours.
- `requirements.txt`: Python packages needed.
