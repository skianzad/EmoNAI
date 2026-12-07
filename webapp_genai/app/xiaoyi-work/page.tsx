import { redirect } from "next/navigation";

/** Legacy route — Xiaoyi Work is now the home page. */
export default function XiaoyiWorkRedirect() {
  redirect("/");
}
