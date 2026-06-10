# Sudoku Solver - AI Project

A web-based Sudoku solver using **Backtracking Algorithm with Minimum Remaining Values (MRV) Heuristic**. This implements a Constraint Satisfaction Problem (CSP) approach.

## Features

- ✅ Backtracking algorithm with MRV heuristic
- ✅ Constraint checking (row, column, 3x3 subgrid)
- ✅ Interactive web interface
- ✅ Optional image upload with OCR (OpenCV + pytesseract)

## Algorithm

The solver uses:
- **Backtracking**: Systematic search with backtracking when constraints are violated
- **MRV (Minimum Remaining Values)**: Heuristic that selects the variable with fewest remaining legal values
- **Constraint Propagation**: Validates row, column, and 3x3 subgrid constraints

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Tesseract OCR (for image upload feature)

**macOS:**
```bash
brew install tesseract
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install tesseract-ocr
```

**Windows:**
Download and install from: https://github.com/UB-Mannheim/tesseract/wiki

**Note:** The image OCR feature is optional. The core solver works without it if you only use manual input.

## Running the Application

1. Start the Flask server:
```bash
python app.py
```

2. Open your browser and navigate to:
```
http://localhost:5000
```

3. Enter a Sudoku puzzle manually or upload an image, then click "Solve Sudoku"

## Project Structure

```
mysudukuproj/
├── app.py              # Flask backend application
├── solver.py           # Sudoku solving logic (backtracking + MRV)
├── requirements.txt    # Python dependencies
├── README.md          # This file
├── templates/
│   └── index.html     # Frontend HTML
└── static/
    └── style.css      # CSS styling
```

## Usage

1. **Manual Input**: Click on cells and enter numbers 1-9. Leave empty for blank cells.
2. **Solve**: Click "Solve Sudoku" to solve the puzzle using backtracking with MRV.
3. **Clear**: Click "Clear Grid" to reset the puzzle.
4. **Image Upload** (Optional): Upload a clear Sudoku image to extract the puzzle automatically.

## Algorithm Explanation

### Backtracking
The algorithm systematically tries values for empty cells. If a value leads to a conflict, it backtracks and tries the next value.

### MRV Heuristic
Instead of processing cells in order, MRV selects the cell with the fewest remaining valid values. This reduces the search space and speeds up solving.

### Constraint Checking
For each number placement, the algorithm checks:
- **Row constraint**: No duplicate in the same row
- **Column constraint**: No duplicate in the same column  
- **3x3 subgrid constraint**: No duplicate in the 3x3 box

## Notes

- The image OCR feature is auxiliary. The core AI logic is the backtracking algorithm (CSP).
- The solver handles all valid Sudoku puzzles.
- If no solution exists, the solver will indicate this.

## License

Educational project for AI course.


