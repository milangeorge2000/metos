"""48 varied prompts: the forecast must hold up across topics, not just on code."""
CODE = [
 "Write a Python function that merges overlapping intervals, with tests.",
 "Implement an LRU cache in Rust with get and put in O(1).",
 "Write a SQL query returning the top 3 products by revenue per region per month.",
 "Fix this Python bug and explain it: def avg(xs): return sum(xs)/len(xs)  # crashes on []",
 "Write a React component with a debounced search box and keyboard navigation.",
 "Implement Dijkstra's algorithm in Go using a priority queue.",
 "Write a bash script that finds the ten largest files under a folder and prints sizes.",
 "Implement a thread-safe bounded queue in C++17.",
 "Write a FastAPI endpoint for uploading a CSV and returning column statistics.",
 "Convert this recursive Fibonacci to an iterative version in Haskell and explain laziness.",
 "Write a Dockerfile for a Node.js app with a small final image.",
 "Implement binary search tree deletion in Java.",
 "Write a TypeScript type that makes selected keys of an object optional.",
 "Write a pandas script that joins two tables and fills missing dates.",
 "Implement matrix multiplication in C with loop blocking and explain the cache effect.",
 "Write a Swift function that parses ISO 8601 dates without Foundation.",
]
REASON = [
 "A train leaves at 9:40 at 72 km/h, another at 10:10 at 96 km/h on the same route. When does the second catch up?",
 "Prove that the square root of 3 is irrational.",
 "How many ways can 5 people sit around a round table if two refuse to sit together?",
 "Find the derivative of x^x and explain each step.",
 "A bag has 4 red and 6 blue balls. Two are drawn without replacement. Probability both are blue?",
 "Explain why quicksort is O(n log n) on average but O(n^2) at worst.",
 "Solve the system 3x + 2y = 16, 5x - y = 5.",
 "Three switches control one bulb in another room. You may enter once. How do you find the right switch?",
 "Explain Bayes' theorem with a medical testing example and numbers.",
 "What is the sum of all integers from 1 to 500 divisible by 7?",
 "Design a rate limiter for an API with 10,000 users and compare two approaches.",
 "Estimate how many piano tuners work in Chicago, showing assumptions.",
]
PROSE = [
 "Explain how vaccines train the immune system, for a curious teenager.",
 "Write a short story about a lighthouse keeper who receives a letter from the sea.",
 "Compare renting and buying a home, with honest tradeoffs.",
 "Summarise the causes of the First World War.",
 "Write a polite email asking a landlord to repair a broken heater.",
 "Describe how a violin makes sound.",
 "Give me a three-day itinerary for Lisbon on a small budget.",
 "Explain inflation without using jargon.",
 "Write a product description for a hand-made ceramic mug.",
 "What are the main arguments for and against nuclear power?",
 "How do I make a sourdough starter from scratch?",
 "Explain the plot structure of a typical detective novel.",
]
OTHER = [
 "Explique la photosynthèse à un élève de dix ans.",
 "Escribe una receta sencilla de tortilla de patatas.",
 "用简单的语言解释什么是区块链。",
 "Erkläre den Unterschied zwischen Wetter und Klima.",
 "भारत में मानसून कैसे बनता है, सरल शब्दों में समझाइए।",
 "日本の四季について短い紹介文を書いてください。",
 "Return a JSON object describing three fictional employees with name, role and skills.",
 "Create a markdown table comparing five programming languages by typing, speed and use.",
]
PROMPTS = [(g, p) for g, ps in (("code", CODE), ("reason", REASON), ("prose", PROSE), ("other", OTHER)) for p in ps]
assert len(PROMPTS) == 48
