from flask import Flask, render_template, request, jsonify
from solver import solve_sudoku
import cv2
import numpy as np
import pytesseract
from PIL import Image
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Check if Tesseract is available
TESSERACT_AVAILABLE = True
try:
    pytesseract.get_tesseract_version()
except Exception:
    TESSERACT_AVAILABLE = False
    print("Warning: Tesseract OCR not found. Image upload feature will not work.")
    print("Install Tesseract: brew install tesseract (macOS) or sudo apt-get install tesseract-ocr (Linux)")


def find_sudoku_grid(image):
    """
    Find and extract the Sudoku grid from the image.
    This is an auxiliary feature - the core AI logic is backtracking (CSP).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply adaptive thresholding
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                    cv2.THRESH_BINARY_INV, 11, 2)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # Find the largest contour (likely the grid)
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Approximate the contour to a polygon
    epsilon = 0.02 * cv2.arcLength(largest_contour, True)
    approx = cv2.approxPolyDP(largest_contour, epsilon, True)
    
    # If we found a quadrilateral (4 corners)
    if len(approx) == 4:
        # Get the four corners
        points = approx.reshape(4, 2)
        
        # Order points: top-left, top-right, bottom-right, bottom-left
        rect = np.zeros((4, 2), dtype="float32")
        s = points.sum(axis=1)
        rect[0] = points[np.argmin(s)]  # top-left
        rect[2] = points[np.argmax(s)]  # bottom-right
        
        diff = np.diff(points, axis=1)
        rect[1] = points[np.argmin(diff)]  # top-right
        rect[3] = points[np.argmax(diff)]  # bottom-left
        
        # Calculate dimensions of the new image
        (tl, tr, br, bl) = rect
        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))
        
        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))
        
        # Destination points for perspective transform
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]], dtype="float32")
        
        # Compute perspective transform matrix and apply it
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(gray, M, (maxWidth, maxHeight))
        
        return warped
    
    # If no quadrilateral found, return the whole image
    return gray


def preprocess_cell(cell_img):
    """
    Preprocess a single cell for better OCR recognition.
    """
    # Resize cell to larger size for better OCR
    cell_resized = cv2.resize(cell_img, (60, 60), interpolation=cv2.INTER_CUBIC)
    
    # Apply thresholding
    _, thresh = cv2.threshold(cell_resized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Remove small noise
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # Add padding
    padded = cv2.copyMakeBorder(cleaned, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
    
    return padded


def extract_digit_from_cell(cell_img):
    """
    Extract a single digit from a cell using OCR.
    Returns the digit (1-9) or 0 if no digit found.
    """
    if not TESSERACT_AVAILABLE:
        return 0
    
    try:
        # Preprocess the cell
        processed = preprocess_cell(cell_img)
        
        # Try multiple OCR configurations for better accuracy
        configs = [
            r'--oem 3 --psm 10 -c tessedit_char_whitelist=123456789',  # Single character
            r'--oem 3 --psm 8 -c tessedit_char_whitelist=123456789',   # Single word
            r'--oem 3 --psm 7 -c tessedit_char_whitelist=123456789',   # Single line
        ]
        
        for config in configs:
            try:
                text = pytesseract.image_to_string(processed, config=config).strip()
                # Extract first digit found
                for char in text:
                    if char.isdigit() and '1' <= char <= '9':
                        return int(char)
            except Exception:
                continue
    except Exception as e:
        print(f"OCR error in extract_digit_from_cell: {e}")
    
    return 0


def extract_sudoku_from_image(image_path):
    """
    Extract Sudoku digits from image using OCR.
    This is an auxiliary feature - the core AI logic is backtracking (CSP).
    Returns a 9x9 grid (list of lists) with 0 for empty cells.
    """
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        # Find and extract the Sudoku grid
        grid_image = find_sudoku_grid(img)
        if grid_image is None:
            # If grid detection failed, use the whole image
            grid_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Resize to a standard size for consistent cell extraction
        target_size = 450  # 9 * 50
        grid_image = cv2.resize(grid_image, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        
        # Calculate cell dimensions
        cell_size = target_size // 9
        
        grid = [[0 for _ in range(9)] for _ in range(9)]
        
        # Extract each cell with some padding to avoid border issues
        padding = 2
        for row in range(9):
            for col in range(9):
                y1 = max(0, row * cell_size + padding)
                y2 = min(target_size, (row + 1) * cell_size - padding)
                x1 = max(0, col * cell_size + padding)
                x2 = min(target_size, (col + 1) * cell_size - padding)
                
                cell = grid_image[y1:y2, x1:x2]
                
                # Skip if cell is too small
                if cell.size == 0:
                    continue
                
                # Extract digit from cell
                digit = extract_digit_from_cell(cell)
                grid[row][col] = digit
        
        return grid
    except Exception as e:
        error_msg = str(e)
        print(f"OCR Error in extract_sudoku_from_image: {error_msg}")
        import traceback
        traceback.print_exc()
        
        # Provide more specific error messages
        if "tesseract" in error_msg.lower() or "TesseractNotFoundError" in str(type(e)):
            raise Exception("Tesseract OCR is not installed. Please install it:\n\nmacOS: brew install tesseract\nLinux: sudo apt-get install tesseract-ocr")
        elif "cannot identify image" in error_msg.lower():
            raise Exception("Could not read the image file. Please ensure it's a valid image format (JPG, PNG, etc.)")
        else:
            raise Exception(f"Error processing image: {error_msg}")


@app.route('/')
def welcome():
    """Render the welcome page."""
    return render_template('welcome.html')


@app.route('/game')
def game():
    """Render the main Sudoku solver page."""
    return render_template('index.html')


@app.route('/solve', methods=['POST'])
def solve():
    """Solve the Sudoku puzzle sent from the frontend."""
    try:
        data = request.json
        grid = data.get('grid', [])
        
        if not grid or len(grid) != 9 or len(grid[0]) != 9:
            return jsonify({'error': 'Invalid grid format'}), 400
        
        # Convert to list of lists of integers
        puzzle = [[int(cell) if cell else 0 for cell in row] for row in grid]
        
        # Solve using backtracking with MRV
        solution = solve_sudoku(puzzle)
        
        if solution:
            return jsonify({
                'success': True,
                'grid': solution
            })
        else:
            return jsonify({
                'success': False,
                'error': 'No solution exists for this puzzle'
            })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/upload', methods=['POST'])
def upload():
    """Handle image upload and extract Sudoku grid."""
    try:
        if not TESSERACT_AVAILABLE:
            return jsonify({
                'success': False,
                'error': 'Tesseract OCR is not installed. Please install it to use the image upload feature.\n\nmacOS: brew install tesseract\nLinux: sudo apt-get install tesseract-ocr'
            }), 400
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check if auto-solve is requested
        auto_solve = request.form.get('auto_solve', 'false').lower() == 'true'
        
        # Validate file extension
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({
                'success': False,
                'error': f'Invalid file type. Please upload an image file (JPG, PNG, GIF, BMP, or WEBP).'
            }), 400
        
        # Save uploaded file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        try:
            file.save(filepath)
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Error saving file: {str(e)}'
            }), 500
        
        # Extract Sudoku grid from image
        # Note: This OCR feature is auxiliary - the core AI logic is backtracking (CSP)
        grid = None
        try:
            grid = extract_sudoku_from_image(filepath)
        except Exception as e:
            # Clean up file before returning error
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except:
                    pass
            return jsonify({
                'success': False,
                'error': str(e)
            }), 500
        finally:
            # Clean up file after processing
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except:
                    pass
        
        if grid is None:
            return jsonify({
                'success': False,
                'error': 'Could not process image. Please ensure the image is clear and contains a visible Sudoku grid.'
            })
        
        # Count how many cells were extracted
        extracted_count = sum(1 for row in grid for cell in row if cell != 0)
        
        # If auto-solve is requested, solve the puzzle
        solution = None
        if auto_solve:
            solution = solve_sudoku(grid)
        
        return jsonify({
            'success': True,
            'grid': grid,
            'extracted_count': extracted_count,
            'solved': solution if auto_solve else None,
            'message': f'Extracted {extracted_count} numbers from image.' + (' Puzzle solved!' if auto_solve and solution else '')
        })
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5001)

