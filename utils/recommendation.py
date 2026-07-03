"""
Recommendation Logic Module

This module provides recommendation classes that translate ML model
predictions into human-readable, actionable recommendations for
students using the Campus Companion AI application.

Each recommender class exposes a single public method:

    get_recommendation(prediction: str) -> str

which takes a prediction label and returns a recommendation string.
"""

from typing import Dict, Any, List


class CanteenRecommender:
    """
    Provides recommendations based on canteen crowd level predictions.

    Translates predicted crowd levels (Low, Medium, High) into
    actionable advice about when to visit the canteen.

    Usage:
        recommender = CanteenRecommender()
        msg = recommender.get_recommendation("Low")
    """

    # Mapping of prediction labels to recommendation messages
    _RECOMMENDATIONS: Dict[str, str] = {
        "Low": "Great time to visit. Very little waiting expected.",
        "Medium": "Moderate crowd. You should find seating with a short wait.",
        "High": "Heavy crowd expected. Consider waiting 20\u201330 minutes or visiting another canteen.",
    }

    def get_recommendation(self, prediction: str) -> str:
        """
        Return a recommendation string for the given canteen crowd level.

        Args:
            prediction: One of 'Low', 'Medium', or 'High'.

        Returns:
            A human-readable recommendation message.

        Raises:
            ValueError: If the prediction is not a recognised crowd level.
        """
        if prediction not in self._RECOMMENDATIONS:
            valid = list(self._RECOMMENDATIONS.keys())
            raise ValueError(
                f"Unknown canteen crowd level: '{prediction}'. "
                f"Expected one of {valid}."
            )
        return self._RECOMMENDATIONS[prediction]


class LibraryRecommender:
    """
    Provides recommendations based on library seat availability predictions.

    Translates predicted library statuses (Available, Limited, Full) into
    advice about when to visit the library.

    Usage:
        recommender = LibraryRecommender()
        msg = recommender.get_recommendation("Available")
    """

    _RECOMMENDATIONS: Dict[str, str] = {
        "Available": "Many seats are available. Ideal time to study.",
        "Limited": "Seats are filling quickly. Consider arriving soon.",
        "Full": "Library is likely full. Try again later or use another study space.",
    }

    def get_recommendation(self, prediction: str) -> str:
        """
        Return a recommendation string for the given library status.

        Args:
            prediction: One of 'Available', 'Limited', or 'Full'.

        Returns:
            A human-readable recommendation message.

        Raises:
            ValueError: If the prediction is not a recognised library status.
        """
        if prediction not in self._RECOMMENDATIONS:
            valid = list(self._RECOMMENDATIONS.keys())
            raise ValueError(
                f"Unknown library status: '{prediction}'. "
                f"Expected one of {valid}."
            )
        return self._RECOMMENDATIONS[prediction]


class AttendanceRecommender:
    """
    Provides recommendations based on attendance risk predictions.

    Translates predicted risk levels (Safe, Warning, Critical) into
    actionable advice for students about their attendance.

    Usage:
        recommender = AttendanceRecommender()
        msg = recommender.get_recommendation("Safe")
    """

    _RECOMMENDATIONS: Dict[str, str] = {
        "Safe": "Your attendance is healthy. Keep maintaining your consistency.",
        "Warning": "Your attendance is dropping. Attend upcoming classes regularly.",
        "Critical": "Your attendance is critically low. Immediate improvement is recommended.",
    }

    def get_recommendation(self, prediction: str) -> str:
        """
        Return a recommendation string for the given attendance risk level.

        Args:
            prediction: One of 'Safe', 'Warning', or 'Critical'.

        Returns:
            A human-readable recommendation message.

        Raises:
            ValueError: If the prediction is not a recognised risk level.
        """
        if prediction not in self._RECOMMENDATIONS:
            valid = list(self._RECOMMENDATIONS.keys())
            raise ValueError(
                f"Unknown attendance risk level: '{prediction}'. "
                f"Expected one of {valid}."
            )
        return self._RECOMMENDATIONS[prediction]