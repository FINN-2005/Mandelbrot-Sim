import pygame
import cupy as cp
import numpy as np

# Screen resolution
RES = W, H = 800, 600

# Initialize Pygame
pygame.init()
screen = pygame.display.set_mode(RES)
pygame.display.set_caption("3D Rotated Mandelbrot Set")


# Graph range
max_graph_range = (1, 1.5)
min_graph_range = (-2.5, -1.5)

# Mandelbrot parameters
max_iters = 30
really_large = 2

# Rotation angle
rotation_angle = 0

# Precompute pixel-to-graph mappings with CuPy
x_coords = cp.linspace(min_graph_range[0], max_graph_range[0], W)
y_coords = cp.linspace(min_graph_range[1], max_graph_range[1], H)
x_grid, y_grid = cp.meshgrid(x_coords, y_coords)
c_grid = x_grid + 1j * y_grid

def calculate_mandelbrot(c_grid, max_iters, really_large):
    z = cp.zeros_like(c_grid, dtype=cp.complex64)
    iterations = cp.zeros(c_grid.shape, dtype=cp.int32)
    mask = cp.ones(c_grid.shape, dtype=bool)

    for i in range(max_iters):
        z[mask] = z[mask]**2 + c_grid[mask]
        mask = (cp.abs(z) <= really_large) & mask
        iterations[mask] = i + 1

    return iterations

def rotate_x(points, angle):
    cos_angle = cp.cos(angle)
    sin_angle = cp.sin(angle)
    x, y, z = points
    y_new = y * cos_angle - z * sin_angle
    z_new = y * sin_angle + z * cos_angle
    return x, y_new, z_new

def project_to_2d(x, y, z, scale=1000, distance=5):
    factor = scale / (z + distance)
    x_proj = x * factor + W // 2
    y_proj = y * factor + H // 2
    return x_proj, y_proj

def draw(max_iters, angle):
    iterations = calculate_mandelbrot(c_grid, max_iters, really_large)
    z = iterations / max_iters * 2 - 1
    z = z.astype(cp.float32)

    # Flatten arrays
    x = x_grid.flatten()
    y = y_grid.flatten()
    z = z.flatten()

    # Rotate points around X-axis
    x, y, z = rotate_x((x, y, z), angle)

    # Project to 2D screen space
    x_proj, y_proj = project_to_2d(x, y, z)

    # Convert to CPU numpy arrays
    x_proj_np = cp.asnumpy(x_proj).astype(np.int32)
    y_proj_np = cp.asnumpy(y_proj).astype(np.int32)
    iterations_np = cp.asnumpy(iterations).flatten()

    # Create empty black RGB image buffer
    image_buffer = np.zeros((W, H, 3), dtype=np.uint8)

    # Filter points to valid pixel coordinates within screen bounds
    valid_idx = (
        (x_proj_np >= 0) & (x_proj_np < W) &
        (y_proj_np >= 0) & (y_proj_np < H)
    )

    x_valid = x_proj_np[valid_idx]
    y_valid = y_proj_np[valid_idx]
    iter_valid = iterations_np[valid_idx]

    # Map iteration count to grayscale color [0..255]
    colors = (255 * (iter_valid / max_iters)).astype(np.uint8)

    # Fill the pixels in the image buffer
    image_buffer[x_valid, y_valid] = np.stack([colors, colors, colors], axis=1)

    # Create Pygame surface from the buffer and blit to screen
    surf = pygame.surfarray.make_surface(image_buffer)
    screen.blit(surf, (0, 0))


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
                rotation_angle += cp.radians(5)
            elif event.key == pygame.K_LEFT:  # Rotate left
                rotation_angle -= cp.radians(5)

    draw(max_iters, rotation_angle)
    pygame.display.flip()
    # clock.tick(30)  # Cap the frame rate to 30 FPS
