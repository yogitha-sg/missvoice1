document.addEventListener("DOMContentLoaded", () => {
  const sidebar = document.querySelector(".sidebar");
  if (!sidebar) return;

  const currentPath = window.location.pathname.split("/").pop() || "dashboard.html";

  const navItems = [
    { href: "dashboard.html", icon: "fa-table-columns", label: "Dashboard" },
    { href: "search.html", icon: "fa-magnifying-glass", label: "Search User" },
    { href: "connection.html", icon: "fa-user-group", label: "Connections" },
    { href: "chat.html", icon: "fa-comments", label: "Messages" },
    { href: "videocall.html", icon: "fa-video", label: "Video Call" },
    { href: "translate.html", icon: "fa-hands-asl-interpreting", label: "Test AI Sign" },
    { href: "profile.html", icon: "fa-user", label: "Profile" },
    { href: "setting.html", icon: "fa-gear", label: "Settings" }
  ];

  const linksHtml = navItems
    .map(item => {
      const isActive = currentPath === item.href;
      return `<a href="${item.href}" class="${isActive ? "active" : ""}">
                <i class="fa-solid ${item.icon}"></i>
                <span>${item.label}</span>
              </a>`;
    })
    .join("");

  const userName = localStorage.getItem("missvoice_name") || "MissVoice User";
  const userId = localStorage.getItem("missvoice_id") || "missvoice_user";
  const initial = userName.charAt(0).toUpperCase();

  sidebar.innerHTML = `
    <a href="dashboard.html" class="brand">
      <i class="fa-solid fa-hands-asl-interpreting"></i>
      <span>MISSVOICE</span>
    </a>

    <nav class="nav">
      ${linksHtml}
    </nav>

    <div class="profile-box">
      <div class="avatar-badge" id="sidebarAvatar">${initial}</div>
      <div class="profile-meta">
        <strong id="sidebarName">${userName}</strong>
        <span id="sidebarId">@${userId}</span>
      </div>
      <a href="index.html" class="logout-icon-btn" id="sidebarLogout" title="Logout">
        <i class="fa-solid fa-right-from-bracket"></i>
      </a>
    </div>
  `;
});