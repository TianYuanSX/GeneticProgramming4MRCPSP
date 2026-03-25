import numpy as np
import warnings

# Example function that triggers a divide by zero warning
def divide_by_zero():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")  # Trigger all warnings
        result = np.array([1.0]) / 0  # This will trigger a RuntimeWarning

        # Check if any warnings were triggered
        if w:
            for warning in w:
                if issubclass(warning.category, RuntimeWarning):
                    print(f"RuntimeWarning captured: {warning.message}")
                    # Handle the warning (e.g., log it, ignore it, raise an error, etc.)

        return result

result = divide_by_zero()
print("Result:", result)