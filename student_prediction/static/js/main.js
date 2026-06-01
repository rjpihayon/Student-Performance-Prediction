/**
 * main.js
 * Global JS for the Student Performance Prediction System
 */

// ── Sidebar toggle (mobile) ────────────────────────────────────────────────
const sidebar  = document.getElementById("sidebar");
const overlay  = document.getElementById("sidebarOverlay");
const toggleBtn = document.getElementById("sidebarToggle");

toggleBtn?.addEventListener("click", () => {
  sidebar.classList.toggle("open");
  overlay.classList.toggle("show");
});
overlay?.addEventListener("click", () => {
  sidebar.classList.remove("open");
  overlay.classList.remove("show");
});

// ── File upload drag & drop ────────────────────────────────────────────────
const uploadZone = document.getElementById("uploadZone");
const fileInput  = document.getElementById("fileInput");
const fileName   = document.getElementById("fileName");

if (uploadZone && fileInput) {
  // Click zone → open picker
  uploadZone.addEventListener("click", (e) => {
    if (e.target.tagName !== "LABEL") fileInput.click();
  });

  // Show chosen file name
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
      fileName.textContent = "📄 " + fileInput.files[0].name;
      uploadZone.style.borderColor = "var(--accent)";
    }
  });

  // Drag-and-drop
  ["dragenter", "dragover"].forEach(evt =>
    uploadZone.addEventListener(evt, (e) => {
      e.preventDefault();
      uploadZone.style.borderColor = "var(--accent)";
      uploadZone.style.background  = "rgba(56,189,248,.06)";
    })
  );
  ["dragleave", "drop"].forEach(evt =>
    uploadZone.addEventListener(evt, (e) => {
      e.preventDefault();
      uploadZone.style.borderColor = "";
      uploadZone.style.background  = "";
    })
  );
  uploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      fileInput.files = files;
      fileName.textContent = "📄 " + files[0].name;
    }
  });
}

// ── Auto-dismiss flash messages after 5 s ────────────────────────────────
document.querySelectorAll(".alert.fade").forEach(el => {
  setTimeout(() => {
    const bsAlert = bootstrap.Alert.getOrCreateInstance(el);
    bsAlert?.close();
  }, 5000);
});
