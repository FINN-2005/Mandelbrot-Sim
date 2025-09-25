import pygame
import numpy as np

# Screen resolution
RES = W, H = 800, 600

# Initialize Pygame
pygame.init()
screen = pygame.display.set_mode(RES)
pygame.display.set_caption("3D Rotated Mandelbrot Set")

# Graph range (real and imaginary)
max_graph_range = (1, 1.5)
min_graph_range = (-2.5, -1.5)

# Mandelbrot parameters
max_iters = 30
really_large = 2

# Rotation angle around the X-axis
rotation_angle = 0

# Precompute pixel-to-graph mappings
x_coords = np.linspace(min_graph_range[0], max_graph_range[0], W)
y_coords = np.linspace(min_graph_range[1], max_graph_range[1], H)
x_grid, y_grid = np.meshgrid(x_coords, y_coords)
c_grid = x_grid + 1j * y_grid

def calculate_mandelbrot(c_grid, max_iters, really_large):
    """Efficiently compute Mandelbrot set values for the entire grid."""
    z = np.zeros_like(c_grid, dtype=np.complex64)
    iterations = np.zeros(c_grid.shape, dtype=np.int32)
    mask = np.ones(c_grid.shape, dtype=bool)

    for i in range(max_iters):
        z[mask] = z[mask]**2 + c_grid[mask]
        mask = (np.abs(z) <= really_large) & mask
        iterations[mask] = i + 1  # Update iterations for points still in the set

    return iterations

def rotate_x(points, angle):
    """Rotate points in 3D space around the X-axis."""
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)
    x, y, z = points
    y_new = y * cos_angle - z * sin_angle
    z_new = y * sin_angle + z * cos_angle
    return x, y_new, z_new

def project_to_2d(x, y, z, scale=1000, distance=5):
    """Project 3D points onto a 2D plane using perspective projection."""
    factor = scale / (z + distance)
    x_proj = x * factor + W // 2
    y_proj = y * factor + H // 2
    return x_proj, y_proj

def draw(max_iters, angle):
    """Render the Mandelbrot set in 3D with the current max_iters and rotation."""
    iterations = calculate_mandelbrot(c_grid, max_iters, really_large)
    # Map iteration count to a height value (z-axis)
    z = iterations / max_iters * 2 - 1  # Normalize to range [-1, 1]
    z = z.astype(np.float32)

    # Create 3D points
    x = x_grid.flatten()
    y = y_grid.flatten()
    z = z.flatten()

    # Rotate the points around the X-axis
    x, y, z = rotate_x((x, y, z), angle)

    # Project the rotated points back to 2D
    x_proj, y_proj = project_to_2d(x, y, z)

    # Render points
    screen.fill((0, 0, 0))  # Clear the screen
    for px, py, iter_val in zip(x_proj, y_proj, iterations.flatten()):
        color = int(255 * (iter_val / max_iters))
        if 0 <= px < W and 0 <= py < H:
            screen.set_at((int(px), int(py)), (color, color, color))

# Main loop
running = True
clock = pygame.time.Clock()

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        # Adjust max_iters interactively with keyboard input
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_UP:  # Increase iterations
                max_iters += 10
                print('Max Iters:', max_iters)
            elif event.key == pygame.K_DOWN:  # Decrease iterations
                max_iters = max(10, max_iters - 10)
                print('Max Iters:', max_iters)
            elif event.key == pygame.K_RIGHT:  # Rotate right
                rotation_angle += np.radians(5)
            elif event.key == pygame.K_LEFT:  # Rotate left
                rotation_angle -= np.radians(5)

    draw(max_iters, rotation_angle)
    pygame.display.flip()
    clock.tick(30)  # Cap the frame rate to 30 FPS
