"""
Sudoku Solver using Backtracking with Minimum Remaining Values (MRV) Heuristic.

This implements a Constraint Satisfaction Problem (CSP) solver for Sudoku.
The core algorithm is backtracking with MRV heuristic for variable ordering.
"""


def is_valid(grid, row, col, num):
    """
    Check if placing 'num' at position (row, col) is valid.
    Validates constraints: row, column, and 3x3 subgrid.
    
    Args:
        grid: 9x9 Sudoku grid
        row: Row index (0-8)
        col: Column index (0-8)
        num: Number to check (1-9)
    
    Returns:
        True if valid, False otherwise
    """
    # Check row constraint
    for x in range(9):
        if grid[row][x] == num:
            return False
    
    # Check column constraint
    for x in range(9):
        if grid[x][col] == num:
            return False
    
    # Check 3x3 subgrid constraint
    start_row = row - row % 3
    start_col = col - col % 3
    for i in range(3):
        for j in range(3):
            if grid[i + start_row][j + start_col] == num:
                return False
    
    return True


def find_empty_cells(grid):
    """
    Find all empty cells in the grid.
    
    Returns:
        List of (row, col) tuples for empty cells
    """
    empty = []
    for i in range(9):
        for j in range(9):
            if grid[i][j] == 0:
                empty.append((i, j))
    return empty


def count_remaining_values(grid, row, col):
    """
    Count how many valid values can be placed at (row, col).
    This is used for the MRV (Minimum Remaining Values) heuristic.
    
    Args:
        grid: 9x9 Sudoku grid
        row: Row index
        col: Column index
    
    Returns:
        Number of valid values that can be placed
    """
    count = 0
    for num in range(1, 10):
        if is_valid(grid, row, col, num):
            count += 1
    return count


def select_unassigned_variable(grid, empty_cells):
    """
    Select the next variable to assign using MRV (Minimum Remaining Values) heuristic.
    MRV chooses the variable with the fewest remaining legal values.
    
    Args:
        grid: 9x9 Sudoku grid
        empty_cells: List of (row, col) tuples for empty cells
    
    Returns:
        (row, col) tuple of the selected variable
    """
    if not empty_cells:
        return None
    
    # Find the cell with minimum remaining values
    min_remaining = float('inf')
    best_cell = empty_cells[0]
    
    for row, col in empty_cells:
        remaining = count_remaining_values(grid, row, col)
        if remaining < min_remaining:
            min_remaining = remaining
            best_cell = (row, col)
        # If a cell has 0 remaining values, it's a dead end
        if remaining == 0:
            return None
    
    return best_cell


def order_domain_values(grid, row, col):
    """
    Order the domain values for a variable.
    Returns values 1-9 in order (can be enhanced with LCV heuristic).
    
    Args:
        grid: 9x9 Sudoku grid
        row: Row index
        col: Column index
    
    Returns:
        List of valid values to try
    """
    values = []
    for num in range(1, 10):
        if is_valid(grid, row, col, num):
            values.append(num)
    return values


def solve_sudoku(grid):
    """
    Solve Sudoku using backtracking with MRV heuristic.
    
    This is the main solver function - clean and separated from I/O.
    Uses Constraint Satisfaction Problem (CSP) approach:
    1. Select variable using MRV heuristic
    2. Try values in order
    3. Recursively solve
    4. Backtrack if no solution found
    
    Args:
        grid: 9x9 Sudoku grid (list of lists), 0 represents empty cells
    
    Returns:
        Solved 9x9 grid if solution exists, None otherwise
    """
    # Create a copy to avoid modifying the original
    solution = [row[:] for row in grid]
    
    def backtrack():
        """Inner recursive backtracking function."""
        # Find all empty cells
        empty_cells = find_empty_cells(solution)
        
        # If no empty cells, puzzle is solved
        if not empty_cells:
            return True
        
        # Select variable using MRV heuristic
        cell = select_unassigned_variable(solution, empty_cells)
        if cell is None:
            return False  # Dead end - no valid values for some cell
        
        row, col = cell
        
        # Get ordered domain values
        values = order_domain_values(solution, row, col)
        
        # Try each value
        for num in values:
            # Assign value
            solution[row][col] = num
            
            # Recursively solve
            if backtrack():
                return True
            
            # Backtrack: remove assignment if it didn't lead to solution
            solution[row][col] = 0
        
        return False
    
    # Start backtracking
    if backtrack():
        return solution
    else:
        return None


