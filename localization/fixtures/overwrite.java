class Demo {
 void doPost(Request request, Response response) throws Exception {
  String x=request.getParameter("x");
  x="fixed";
  stmt.executeQuery(x);
 }
}
