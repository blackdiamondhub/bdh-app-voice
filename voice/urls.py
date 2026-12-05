from django.urls import path

from . import views

urlpatterns = [
    path("", views.status_page, name="voice_status"),
    path("status.json", views.status_json, name="voice_status_json"),
    path("clips/<str:name>", views.clip, name="voice_clip"),
    path("dataset/", views.dataset_page, name="voice_dataset"),
    path("dataset/download.zip", views.dataset_zip, name="voice_dataset_zip"),
    path("dataset/ai-review", views.dataset_ai_review, name="voice_dataset_ai_review"),
    path("dataset/ai-review.json", views.dataset_ai_review_json, name="voice_dataset_ai_review_json"),
    path("dataset/restore.json", views.dataset_restore_json, name="voice_dataset_restore_json"),
    path("dataset/<str:clip_id>.wav", views.dataset_clip, name="voice_dataset_clip"),
    path("dataset/<str:clip_id>/label", views.dataset_label, name="voice_dataset_label"),
    path("dataset/<str:clip_id>/label.json", views.dataset_label_json, name="voice_dataset_label_json"),
    path("dataset/<str:clip_id>/check.json", views.dataset_check_json, name="voice_dataset_check_json"),
    path("conversations/", views.conversations_page, name="voice_conversations"),
    path("conversations/<str:conversation_id>/", views.conversation_page, name="voice_conversation"),
]
